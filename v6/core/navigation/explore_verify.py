"""Check delivered episodes, recompute floor recall from saved cells and model geometry."""

from dataclasses import asdict

import gc
import numpy as np
from scipy.ndimage import label
from field.verify import outcome
from scripts.check_media import digest, read_json, require
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from v51 import world, rooms, test_cloud
from v51.survey import clean
from v51.matcher import Atlas
from v5.test_rooms import footprint, links
from v5.navigation import Grid
from .explore_rooms import LAYOUTS, scene
from .explore_eval import signature, paths


def floor_mask(model, grid):
    """Independently rebuild the four-neighbour free-floor component containing the stance."""
    clearance, _ = footprint(model)
    y, x = np.indices(grid.static.shape)
    places = grid.xy(np.c_[x.ravel(), y.ravel()])
    dist = clearance(places).reshape(x.shape)
    components, _ = label(dist > 0.34)
    root = components[tuple(grid.ij([0.0, 0.0])[::-1])]
    require(root > 0, "blocked reset")
    return components == root


def check_trial(seed):
    r = read_json(paths(seed))
    require(
        r["seed"] == seed
        and r["layout_spec"] == clean(asdict(LAYOUTS[seed]))
        and r["design"] == LAYOUTS[seed].name,
        "layout",
    )
    require(
        r["plan_sha256"] == digest(paths("plan"))
        and r["initial_cells"] == 0
        and not r["map_loaded"]
        and r["registration"] is None,
        "initial map",
    )
    outcome(r, True)
    folder = inside(f"outputs/maps/v52_explore_{seed}")
    require(
        set(r["map_sha256"]) == {"atlas.npz", "slam.npz", "map.npz", "places.json"},
        "files",
    )
    for k, v in r["map_sha256"].items():
        require(digest(folder / k) == v, k)
    require(r["atlas_keys"] == len(Atlas.load(folder / "atlas.npz")), "atlas")
    grid = Grid()
    with np.load(folder / "map.npz", allow_pickle=False) as z:
        require(
            np.array_equal(z["origin"], grid.origin)
            and z["resolution"] == grid.resolution,
            "calibration",
        )
        grid.static[:] = z["static"]
        t = z["cloud_t"]
        require(
            len(t) == len(z["cloud_xyzrgb"])
            and np.all(np.diff(t) >= 0)
            and (not len(t) or t[-1] <= r["duration_s"] + 0.01),
            "timestamps",
        )
    with scene(seed):
        setup = links(rooms.model(seed, ["can"]), seed)
        model = world.Reset(world.REFERENCE).model(seed, ["can"])
    reference = floor_mask(model, grid)
    total = int(reference.sum())
    unknown, free, blocked = np.bincount(grid.static[reference], minlength=3).tolist()
    c = r["coverage"]
    require(
        total == c["total"]
        and free == c["marked_free"]
        and free / total == c["free_recall"]
        and total - unknown == c["known"],
        "floor mismatch",
    )
    require(
        r["apartment_start"] == world.REFERENCE.tolist()
        and r["steps"] == round(500 * r["duration_s"]),
        "start or step count",
    )
    require(
        abs(np.count_nonzero(grid.static) * grid.resolution**2 - r["mapped_m2"]) < 1e-8,
        "mapped area",
    )
    expected = {
        k: np.array(getattr(LAYOUTS[seed], a)[:2]) - world.REFERENCE[:2]
        for k, a in test_cloud.LABELS.items()
    }
    score = test_cloud._score(r["new_furniture"], expected)
    return dict(
        seed=seed,
        success=r["success"],
        floor=total,
        known_free=free,
        free_recall=free / total,
        missed_unknown=unknown,
        missed_obstacle=blocked,
        setup=setup,
        semantic=score,
        initial_known_m2=r["first_m2"],
        final_known_m2=r["mapped_m2"],
        inventory_snapshots=len(r["inventory_frames"]),
        frontier_moves=sum(x.get("kind") == "frontier" for x in r["actions"]),
        extra_sweeps=sum("new_cells" in x for x in r["inspections"]),
        steps=r["steps"],
    )


def verify():
    guard()
    data = read_json(inside("outputs/reports/v52_explore.json"))
    plan = read_json(paths("plan"))
    require(
        plan["source"] == signature()
        and list(LAYOUTS) == plan["seeds"]
        and digest(paths("plan")) == data["plan_sha256"],
        "plan",
    )
    rows = []
    for seed, s in zip(LAYOUTS, data["rows"], strict=True):
        row = read_json(paths(seed))
        require(
            data["report_sha256"][str(seed)] == digest(paths(seed))
            and all(row[k] == v for k, v in s.items()),
            "summary",
        )
        rows.append(check_trial(seed))
        gc.collect()
    cells = sum(x["floor"] for x in rows)
    free = sum(x["known_free"] for x in rows)
    require(
        cells == data["cells"]
        and free == data["marked_free"]
        and free / cells == data["free_recall"]
        and sum(x["success"] for x in rows) == data["successes"]
        and sum(x["steps"] for x in rows) == data["total_steps"],
        "score",
    )
    return clean(
        dict(
            rows=rows,
            free_recall=free / cells,
            minimum=min(x["free_recall"] for x in rows),
            correct_free=free,
            reference_cells=cells,
            successes=data["successes"],
            steps=data["total_steps"],
            semantic=test_cloud._summary(rows, "semantic"),
            scope="Audited logged contact events and visual servo outcomes, map hashes, reference geometry and coverage. Reuses V5 fixtures, an empty map, one policy, and the same first-visit stance. No motor replay or held-out meshes.",
            source_sha256=digest("v52/explore_verify.py"),
            trials_sha256=digest("outputs/reports/v52_explore.json"),
        )
    )


if __name__ == "__main__":
    result = verify()
    write(paths("verify"), result)
    print("VERIFIED", result["successes"], result["free_recall"], result["semantic"])
