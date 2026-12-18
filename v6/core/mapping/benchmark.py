"""Locked unseen single-object whole-body evaluation. All completed trials count."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import multiprocessing as mp
import gc
import json
import traceback
import numpy as np
from autonomy.benchmark import digest as canonical, _canonical
from field.evaluation import _TRIM
from field.rig import settings
from scripts.check_media import digest, read_json, require
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from v41.benchmark import signature as parent
from vision.yolo import Detector
from . import rooms, world
from .mission import Mission

PLAN = "outputs/reports/v5_plan.json"
OUTPUT = "outputs/reports/v5_evaluation.json"
NET = None
TARGETS = ("can", "bottle", "cup", "apple", "box")


def signature():
    files = [
        "v5/" + k + ".py"
        for k in ["slam", "mission", "rooms", "world", "memory", "navigation"]
    ] + ["v41/contrast.py", "v41/recovery.py"]
    return canonical([parent(), {path: digest(path) for path in files}])


def plan():
    cases = []
    for i in range(100):
        seed = 7500000 + i
        cases.append(
            dict(
                seed=seed,
                order=[TARGETS[(i // 5 + i % 5) % 5]],
                design_id=i % 5,
                design=rooms.layout_name(seed),
                settings=settings(seed),
            )
        )
    return dict(
        control_sha256=signature(),
        driver=digest("v5/benchmark.py"),
        cases=cases,
        scoring="All 100 consecutive cases, empty map and random starting pose. One requested delivery each. Require physical success, measured visual pickup and release, cart passage, full path and final stability. Goal >=90 successes.",
        scope="Five variants of one apartment shell. Four starts per object and layout. All failed trials count; no loaded maps or replacement seeds.",
    )


def score(r):
    if not r["success"]:
        return r.get("reason") or "mission failed"
    if (
        r["completed"] != 1
        or r["fall"]
        or r["collision"]
        or r["dropped"]
        or r["warnings"]
    ):
        return "incomplete physical delivery"
    if not r["traffic_passes"] or not r["odometry"]["tracking"] or r["map_loaded"]:
        return "navigation evidence missing"
    l = r["legs"][0]
    if (
        l["survey"]["label"] != r["order"][0]
        or l["placement_mm"] >= 30
        or l["stance_path_m"] < 3
    ):
        return "target, distance or placement"
    if not any(e.get("camera") == l["side"] + "_wrist" for e in r["observations"]):
        return "missing wrist feedback"
    if not any(
        e["stage"] == "after_release"
        and any(obj["label"] == r["order"][0] for obj in e.get("objects", []))
        for e in r["observations"]
    ):
        return "release not visually verified"
    return None


def run_case(c, folder, key, resume):
    s = c["seed"]
    dest = inside(folder / (str(s) + ".json"))
    if resume and dest.is_file():
        hit = read_json(dest)
        r = hit["row"]
        require(hit["key"] == key and hit["digest"] == canonical(r), "corrupt trial")
    else:
        try:
            t = Mission(s, c["order"], NET)
            r = json.loads(_canonical(t.run()))
            del t
            r["physical_success"] = r["success"]
            r["reason"] = score(r)
            r["success"] = r["reason"] is None
        except Exception as exc:
            r = dict(
                **c,
                success=False,
                physical_success=False,
                reason=str(exc) or "exception",
                completed=0,
                legs=[],
                duration_s=0.0,
                benchmark_exception=traceback.format_exc()
            )
        write(dest, dict(key=key, digest=canonical(r), row=r))
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)
    require(all(c[k] == r[k] for k in c), "Wrong trial")
    return r


def summarize(rows):
    def tally(group):
        return dict(n=len(group), passed=sum(r["success"] for r in group))

    good = [r for r in rows if r["success"]]
    groups = {}
    for k, func in [
        ("design", lambda r: r["design"]),
        ("object", lambda r: r["order"][0]),
        ("difficulty", lambda r: str(r["settings"]["level"])),
    ]:
        groups[k] = {
            t: tally([r for r in rows if func(r) == t])
            for t in sorted(set(map(func, rows)))
        }
    return dict(
        **tally(rows),
        rate=len(good) / len(rows),
        target_met=len(good) >= 90,
        groups=groups,
        failures=[
            dict(seed=r["seed"], reason=r["reason"]) for r in rows if not r["success"]
        ],
        contacts=sum(bool(r.get("collision")) for r in rows),
        falls=sum(bool(r.get("fall")) for r in rows),
        drops=sum(bool(r.get("dropped")) for r in rows),
        total_steps=sum(r.get("steps", 0) for r in rows),
        exposures=sum(r.get("views", 0) for r in rows),
        verified_loops=sum(
            r.get("odometry", {}).get("verified_loops", 0) for r in rows
        ),
        episodes_with_verified_loops=sum(
            r.get("odometry", {}).get("verified_loops", 0) > 0 for r in rows
        ),
        map_m2_mean=float(np.mean([r["mapped_m2"] for r in good])) if good else None,
        placement_mm_mean=(
            float(np.mean([r["legs"][0]["placement_mm"] for r in good]))
            if good
            else None
        ),
        localization_rms_mm_mean=(
            float(np.mean([r["localization_rms_mm"] for r in good])) if good else None
        ),
        arms=dict(Counter(r["legs"][0]["side"] for r in good))
    )


def run(workers, resume):
    global NET
    guard()
    p = plan()
    if not inside(PLAN).exists():
        write(PLAN, p)
    require(p == read_json(PLAN), "plan changed")
    key = canonical(p)
    folder = inside(".tmp/v5/" + key[:20])
    folder.mkdir(exist_ok=True, parents=True)
    print("Locked", key, "workers", workers, flush=True)
    NET = Detector()
    results = {}
    for attempt in range(3):
        try:
            with ProcessPoolExecutor(
                max_workers=max(1, workers - attempt), mp_context=mp.get_context("fork")
            ) as pool:
                jobs = [
                    pool.submit(run_case, c, folder, key, resume or attempt > 0)
                    for c in p["cases"]
                    if c["seed"] not in results
                ]
                for f in as_completed(jobs):
                    row = f.result()
                    results[row["seed"]] = row
                    print(
                        len(results),
                        row["seed"],
                        row["order"][0],
                        row["success"],
                        row["reason"],
                        flush=True,
                    )
            break
        except BrokenProcessPool:
            print("Worker lost; restoring complete records", flush=True)
            if attempt == 2:
                raise
    rows = [results[c["seed"]] for c in p["cases"]]
    require(p == plan(), "controller changed")
    report = dict(
        signature=key,
        summary=summarize(rows),
        trials_sha256=canonical(rows),
        trials=rows,
    )
    write(OUTPUT, report)
    print(report["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run(a.workers, a.resume)
