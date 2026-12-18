"""Pre-register cases before loading the detector. No retry or replacement of failures."""

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from autonomy.benchmark import _canonical, digest
from field import scene, packing
from field.evaluation import _TRIM
from field.rig import settings
from field.sequence import ORDERS
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from vision.yolo import Detector
from .mission import Mission
from .objects import CLASSES

NET = None
PLAN = "outputs/reports/v41_plan.json"
REPORT = "outputs/reports/v41_evaluation.json"
REGRESSION = [
    (2260530, ["can"]),
    (2260542, ["cup"]),
    (2260570, ["can"]),
    (2260574, ["box"]),
    (2260586, ["bottle"]),
    (2260702, ["cup"]),
    (3261014, ["box", "cup", "bottle"]),
]


def signature():
    return digest(
        dict(
            parent=packing.signature(),
            modules={
                m: hashlib.sha256(inside("v41/" + m + ".py").read_bytes()).hexdigest()
                for m in (
                    "mission",
                    "navigation",
                    "objects",
                    "localization",
                    "receiver",
                )
            },
        )
    )


def case(seed, order):
    return dict(seed=seed, order=list(order), settings=settings(seed))


def protocol():
    # Eligibility uses reset geometry only. Neither states during execution
    # nor the outcome, hand selected, start quality or path enter sampling.
    cola = []
    counts = Counter()
    for s in range(5265000, 5275000):
        i = settings(s)["level"]
        if counts[i] == 10:
            continue
        _, pts, src = scene.episode(s, "can")
        dist = np.linalg.norm(np.array(pts["can"][:2]) - scene.environment(s)["B"])
        if src == "A" and 3.75 <= dist <= 4.05:
            cola.append(case(s, ["can"]))
            counts[i] += 1
            if len(cola) == 30:
                break
    if len(cola) != 30:
        raise ValueError("Empty stratum")
    return dict(
        control_sha256=signature(),
        driver_sha256=digest(
            {
                k: hashlib.sha256(inside(k).read_bytes()).hexdigest()
                for k in (
                    "v41/benchmark.py",
                    "field/sequence.py",
                    "autonomy/benchmark.py",
                )
            }
        ),
        selection="triple: consecutive seeds, 5 cyclic orders. cola: first 10 per level from 5265000 with source A and reset can to B center distance 3.75 to 4.05 m. single: one per identity. regression: 7 selected historical failures.",
        scoring="Physical success for the whole episode. For cola also require 3 <= measured 50 Hz stance path during carry <= 5 m. Report which hand was used separately. Triple goal >= 90%. No retries of failed episodes.",
        batches=dict(
            triple=[case(4263000 + i, ORDERS[i % 5]) for i in range(60)],
            cola=cola,
            single=[case(6267000 + i, [name]) for i, name in enumerate(CLASSES)],
            regression=[case(s, o) for s, o in REGRESSION],
        ),
    )


def score(batch, row):
    if not row["success"]:
        return row.get("reason") or "incomplete"
    if (
        row["completed"] != len(row["order"])
        or row["warnings"]
        or row["fall"]
        or row["dropped"]
        or row["collision"]
    ):
        return "unsafe or incomplete"
    if batch == "cola" and not 3 <= row["legs"][0].get("stance_path_m", -1) <= 5:
        return "carry distance outside 3–5 m"
    return None


def trial(batch, c, folder, sig, resume):
    seed = c["seed"]
    path = inside(folder / f"{seed}.json")
    if resume and path.is_file():
        a = json.loads(path.read_text())
        r = a["row"]
        if (
            a["sig"] != sig
            or digest(r) != a["digest"]
            or any(r[k] != v for k, v in c.items())
        ):
            raise ValueError("trial integrity " + str(seed))
        return r
    try:
        r = Mission(seed, c["order"], NET).run()
        if any(r[k] != v for k, v in c.items()):
            raise ValueError("Wrong case")
        r["failure"] = score(batch, r)
        r["passed"] = r["failure"] is None
        r = json.loads(_canonical(r))
    except Exception as e:
        r = dict(
            **c,
            success=False,
            passed=False,
            reason=str(e),
            failure=str(e) or "exception",
            completed=0,
            legs=[],
            recoveries=[],
            duration_s=0,
            benchmark_exception=traceback.format_exc(),
        )
    write(path, dict(sig=sig, digest=digest(r), row=r))
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)
    return r


def summarize(rows):
    ok = sum(r["passed"] for r in rows)
    by_level = {}
    for i in range(3):
        group = [r for r in rows if r["settings"]["level"] == i]
        by_level[str(i)] = dict(n=len(group), passed=sum(r["passed"] for r in group))
    return dict(
        n=len(rows),
        passed=ok,
        rate=ok / len(rows),
        physical=sum(r["success"] for r in rows),
        completed=sum(r["completed"] for r in rows),
        requested=sum(len(r["order"]) for r in rows),
        by_level=by_level,
        backoffs=sum(bool(r.get("spawn", {}).get("backoff_m")) for r in rows),
        actions=dict(Counter(e["action"] for r in rows for e in r["recoveries"])),
        failures=[
            dict(seed=r["seed"], reason=r["failure"]) for r in rows if not r["passed"]
        ],
    )


def run(workers, resume=False):
    global NET
    guard()
    if workers < 1:
        raise ValueError("workers")
    p = protocol()
    if inside(PLAN).exists():
        if p != json.loads(inside(PLAN).read_text()):
            raise ValueError("Protocol changed. Keep historical evidence.")
    else:
        write(PLAN, p)
    sig = digest(p)
    folder = inside(".tmp/v41/" + sig[:20])
    folder.mkdir(parents=True, exist_ok=True)
    print("Locked", sig, {k: len(v) for k, v in p["batches"].items()}, flush=True)
    NET = Detector()
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("fork")
    ) as pool:
        jobs = {
            pool.submit(trial, k, c, folder, sig, resume): k
            for k in ("single", "cola", "triple", "regression")
            for c in p["batches"][k]
        }
        for i, f in enumerate(as_completed(jobs), 1):
            r = f.result()
            results[r["seed"]] = r
            print(
                f"{i}/{len(jobs)}",
                jobs[f],
                r["seed"],
                r["order"],
                r["completed"],
                r["passed"],
                r["failure"],
                flush=True,
            )
    if p != protocol():
        raise ValueError("Protocol changed during run")
    report = dict(signature=sig, batches={})
    for k, cases in p["batches"].items():
        rows = [results[c["seed"]] for c in cases]
        report["batches"][k] = dict(
            summary=summarize(rows), trials=rows, trials_sha256=digest(rows)
        )
        print(k, report["batches"][k]["summary"], flush=True)
    write(REPORT, report)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--resume", action="store_true")
    o = a.parse_args()
    run(o.workers, o.resume)
