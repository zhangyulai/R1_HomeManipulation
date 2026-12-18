"""Read-only development checks for offline map completion. No held-out tours."""

from copy import deepcopy
import json

import numpy as np

from scripts.check_media import digest
from scripts.safety import inside
from .cloud import enhance

LABELS = {"dining_table": "dining", "coffee_table": "coffee", "sofa": "sofa"}
LIMIT_MM = 150.0


def _score(items, truth):
    errors = {}
    hits = set()
    for obj in items:
        label = obj["label"]
        err = float(np.linalg.norm(truth[label] - obj["xyz"][:2]) * 1000)
        errors[obj["id"]] = err
        if err <= LIMIT_MM:
            hits.add(label)
    return dict(
        xy_mm=errors,
        true_positive=len(hits),
        false_positive=len(items) - len(hits),
        missed=sorted(set(LABELS) - hits),
    )


def _summary(rows, field):
    tp = sum(r[field]["true_positive"] for r in rows)
    fp = sum(r[field]["false_positive"] for r in rows)
    total = len(LABELS) * len(rows)
    errors = [v for r in rows for v in r[field]["xy_mm"].values()]
    return dict(
        possible=total,
        true_positive=tp,
        false_positive=fp,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / total,
        median_xy_mm=float(np.median(errors)) if errors else None,
        max_xy_mm=max(errors, default=None),
        hits_by_class={k: sum(k not in r[field]["missed"] for r in rows) for k in LABELS},
    )


def evaluate():
    """Evaluate the ten development archives at their original and changed XY frames."""
    rng = np.random.default_rng(510)
    results = []
    for seed in range(8510, 8520):
        trial = inside(f"outputs/reports/v51_map_{seed}.json")
        archive = inside(f"outputs/maps/v51_{seed}/map.npz")
        record = json.loads(trial.read_text())
        checksum = digest(archive)
        if record["seed"] != seed or checksum != record["map_sha256"]["map.npz"]:
            raise ValueError(f"Mismatched first-visit cloud for {seed}")
        with np.load(archive, allow_pickle=False) as z:
            cloud, t = z["cloud_xyzrgb"], z["cloud_t"]
        prior = record["furniture"]
        enhanced = enhance(cloud, t, prior)
        if enhanced[: len(prior)] != prior:
            raise AssertionError("Earlier observations must be preserved")
        yaw = rng.uniform(-np.pi, np.pi)
        shift = rng.uniform(-2.0, 2.0, 2)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        moved = deepcopy(prior)
        for obj in moved:
            obj["xyz"][:2] = (R @ obj["xyz"][:2] + shift).tolist()
            obj["yaw"] = obj.get("yaw", 0.0) + yaw
        cloud[:, :2] = cloud[:, :2] @ R.T + shift
        alternate = enhance(cloud, t, moved)
        results.append((seed, prior, enhanced, alternate, R, shift, checksum, digest(trial)))

    # Import the simulator's layout reference only once all predictions are complete.
    from .rooms import PLANS
    from .world import REFERENCE

    rows = []
    for seed, prior, enhanced, alternate, R, shift, checksum, trial_hash in results:
        plan = PLANS[seed % len(PLANS)]
        expected = {
            k: np.asarray(getattr(plan, attr)[:2]) - REFERENCE[:2] for k, attr in LABELS.items()
        }
        transformed = {k: R @ xy + shift for k, xy in expected.items()}
        rows.append(
            dict(
                seed=seed,
                map_sha256=checksum,
                trial_sha256=trial_hash,
                baseline=_score(prior, expected),
                enhanced=_score(enhanced, expected),
                reframed=_score(alternate, transformed),
                added=enhanced[len(prior) :],
            )
        )
    return dict(
        scope="Offline completion of the ten reference maps used for development. "
        "Reframing reuses these same observations. No held-out or navigation results.",
        source_sha256=digest("v51/cloud.py"),
        test_sha256=digest("v51/test_cloud.py"),
        threshold_mm=LIMIT_MM,
        baseline=_summary(rows, "baseline"),
        enhanced=_summary(rows, "enhanced"),
        reframed=_summary(rows, "reframed"),
        layouts=rows,
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
