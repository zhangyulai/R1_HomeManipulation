"""Parallel V3 missions with per-seed, content-checked resume on Linux.

Run from the project root after sourcing runtime.env. --start is the first
seed, inclusive. --pilot has a separate default seed range, cache and report.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import traceback

import numpy as np
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from vision.yolo import Detector, NAMES
from whole_table.benchmark import signature as previous_signature

COUNT = 100
FIRST = {"nav": 321001, "full": 341001}
PILOT_FIRST = {"nav": 381001, "full": 391001}
SOURCES = (
    "scene",
    "tables",
    "surfaces",
    "mission",
    "mapping",
    "perceive",
    "navigation",
)
NET = None


def signature():
    """Hash the simulation and its dependencies, excluding display and review tools."""
    h = hashlib.sha256(previous_signature().encode("ascii"))
    for stem in SOURCES:
        path = f"autonomy/{stem}.py"
        h.update(path.encode("ascii"))
        h.update(hashlib.sha256(inside(path).read_bytes()).digest())
    return h.hexdigest()


def _json_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"Not JSON data: {type(x).__name__}")


def _canonical(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=_json_value,
    ).encode("utf-8")


def digest(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def job(mode, seed, target):
    import gc

    gc.collect()  # Release cyclic observer graphs from the preceding episode.
    from autonomy.mission import Mission

    try:
        task = Mission(seed, target, NET, nav_only=mode == "nav")
        row = json.loads(_canonical(task.run()))
        if (
            row["seed"] != seed
            or row["target"] != target
            or type(row["success"]) is not bool
        ):
            raise ValueError(
                "Mission returned a mismatched trial identity or success flag"
            )
        return row
    except Exception as exc:
        # Keep unexpected worker-level failures in the denominator. A broken
        # pool or interrupt propagates so valid cache entries can be resumed.
        return dict(
            seed=seed,
            target=target,
            success=False,
            reason=f"{type(exc).__name__}: {exc}",
            benchmark_exception=traceback.format_exc(),
        )


def _values(rows, key):
    for row in rows:
        v = row.get(key)
        if key in ("views", "replans") and isinstance(v, (list, dict)):
            v = len(v)
        if isinstance(v, (int, float)) and np.isfinite(v):
            yield v


def _stats(rows, key):
    values = list(_values(rows, key))
    if not values:
        return dict(n=0)
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        min=min(values),
        max=max(values),
        p95=float(np.percentile(values, 95)),
    )


def summary(rows):
    def counts(items):
        n = len(items)
        passed = sum(r["success"] for r in items)
        return dict(
            n=n, passed=passed, failed=n - passed, rate=passed / n if n else None
        )

    def group(key):
        groups = {}
        for r in rows:
            label = str(r[key]) if r.get(key) is not None else "unknown"
            groups.setdefault(label, []).append(r)
        return {label: counts(items) for label, items in sorted(groups.items())}

    passed = [r for r in rows if r["success"]]
    counters = ("collision", "fall", "dropped", "warnings", "benchmark_exception")
    total_keys = (
        "steps",
        "duration_s",
        "planned_distance_m",
        "carry_m",
        "replans",
        "wait_s",
        "views",
    )
    stats_keys = total_keys + ("placement_mm", "vision_error_mm")
    totals = {
        k: sum(values) if (values := list(_values(rows, k))) else None
        for k in total_keys
    }
    return dict(
        **counts(rows),
        by_target=group("target"),
        by_side=group("side"),
        by_source=group("source"),
        counters={k: sum(bool(r.get(k)) for r in rows) for k in counters},
        **totals,
        successful={k: _stats(passed, k) for k in stats_keys},
        failures=[
            {
                k: r.get(k)
                for k in (
                    "seed",
                    "target",
                    "source",
                    "side",
                    "reason",
                    "collision",
                    "fall",
                    "dropped",
                    "row_sha256",
                )
            }
            for r in rows
            if not r["success"]
        ],
    )


def _record(row, mode, code, pilot):
    row = dict(row, mode=mode, signature=code, pilot=pilot)
    row.pop("row_sha256", None)
    row["row_sha256"] = digest(row)
    return row


def cache_read(path, mode, code, pilot, seed, target):
    try:
        doc = json.loads(inside(path).read_text())
        row = doc["row"]
        if (
            doc["code"] == code
            and row["seed"] == seed
            and row["target"] == target
            and type(row["success"]) is bool
            and row == _record(row, mode, code, pilot)
        ):
            return row
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        pass
    return None


def run(mode, count=COUNT, start=None, workers=6, resume=False, pilot=False):
    global NET
    if start is None:
        start = (PILOT_FIRST if pilot else FIRST)[mode]
    code = signature()
    label = "v3_" + mode + ("_pilot" if pilot else "")
    folder = inside(f".tmp/v3/{label}_{code[:16]}")
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    pending = []
    for i in range(count):
        seed = start + i
        target = NAMES[i % len(NAMES)]
        path = inside(folder / f"{seed}_{target}.json")
        row = cache_read(path, mode, code, pilot, seed, target) if resume else None
        if row is None:
            pending.append((seed, target, path))
        else:
            rows[seed] = row

    print(label, code, "start", start, "count", count, "resumed", len(rows), flush=True)
    if pending:
        # Load the exact same CPU weights once, before any EGL context,
        # camera thread, or inference. Linux fork shares read-only weights.
        NET = Detector() if mode == "full" else None
        with ProcessPoolExecutor(
            max_workers=min(workers, len(pending)), mp_context=mp.get_context("fork")
        ) as pool:
            work = {
                pool.submit(job, mode, seed, target): (seed, target, path)
                for seed, target, path in pending
            }
            for f in as_completed(work):
                seed, target, path = work[f]
                row = rows[seed] = _record(f.result(), mode, code, pilot)
                write(path, dict(code=code, row=row))
                print(
                    f"{len(rows)}/{count}",
                    seed,
                    target,
                    "PASS" if row["success"] else "FAIL",
                    row.get("reason") or "-",
                    flush=True,
                )
    if code != signature():
        raise RuntimeError(
            "Simulation changed during the batch. Restart using the new signature."
        )
    trials = [rows[seed] for seed in range(start, start + count)]
    stats = summary(trials)
    stats.update(signature=code, trials_sha256=digest(trials))
    report = dict(
        mode=mode,
        pilot=pilot,
        signature=code,
        first_seed=start,
        count=count,
        target_cycle=list(NAMES),
        summary=stats,
        trials=trials,
    )
    write(f"outputs/reports/{label}.json", report)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["nav", "full"])
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--start", type=int, help="Inclusive first seed")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching results, including failures",
    )
    p.add_argument(
        "--pilot", action="store_true", help="Separate pilot seeds, cache and report"
    )
    args = p.parse_args()
    if (
        args.workers < 1
        or args.count < 1
        or (args.start is not None and args.start < 0)
    ):
        p.error("Require positive --workers and --count, and a nonnegative --start")
    guard()
    report = run(**vars(args))
    if report["summary"]["counters"]["benchmark_exception"]:
        raise SystemExit(
            "Unexpected worker exceptions are recorded as failures in the report."
        )


if __name__ == "__main__":
    main()
