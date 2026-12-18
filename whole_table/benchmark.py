"""One hundred full random missions. Failures are persisted under the same rules as successes."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import multiprocessing as mp
import hashlib, json, time
import numpy as np
from scripts.safety import inside, guard
from tasks.tabletop_cli import signature as v2_signature, write
from whole_table.mission import Mission
from whole_table.world import NAMES, random_table
from simulation.tabletop import model
from vision.yolo import Detector

FIRST = 947001
COUNT = 100
HOLDOUT = 978001


def signature(checked=True):
    h = hashlib.sha256(v2_signature().encode())
    for name in ["motion", "mission", "planning", "skills", "survey", "world"]:
        h.update(inside("whole_table/" + name + ".py").read_bytes())
    for path in ["assets/robots/r1/r1.xml", "configs/task.yaml"]:
        h.update(inside(path).read_bytes())
    if checked:
        h.update(inside("whole_table/protection.py").read_bytes())
    return h.hexdigest()


def summary(rows):
    def counts(rs):
        return dict(n=len(rs), passed=sum(r["success"] for r in rs))

    def group(k, vals):
        return {
            v: counts([r for r in rows if r["legs"][0].get("plan", {}).get(k) == v]) for v in vals
        }

    def stats(k):
        values = [r["legs"][0][k] for r in rows if r["success"]]
        if not values:
            return {}
        return dict(
            mean=float(np.mean(values)),
            max=float(max(values)),
            min=float(min(values)),
            p95=float(np.percentile(values, 95)),
        )

    return dict(
        **counts(rows),
        by_target={k: counts([r for r in rows if r["order"] == [k]]) for k in NAMES},
        by_edge=group("edge", ["west", "east", "north", "south"]),
        by_side=group("side", ["left", "right"]),
        failures=[
            dict(seed=r["seed"], reason=r["reason"], collision=r["collision"])
            for r in rows
            if not r["success"]
        ],
        counters={
            k: sum(bool(r[k]) for r in rows) for k in ("dropped", "fall", "collision", "warnings")
        },
        steps=sum(r["steps"] for r in rows),
        duration_s=round(sum(r["duration_s"] for r in rows), 2),
        additional_searches=sum(
            any(f["stage"] == "search" for f in r["observations"]) for r in rows
        ),
        sources={
            k: sum(r["legs"][0].get("survey", {}).get("source") == k for r in rows)
            for k in ("yolo+rgbd", "rgbd")
        },
        successful={
            k: stats(k)
            for k in (
                "placement_mm",
                "vision_error_mm",
                "max_slip_mm",
                "max_tilt_deg",
                "min_finger_N",
                "carry_m",
            )
        },
    )


def job(i, checked, first):
    from .protection import CheckedMission

    cls = CheckedMission if checked else Mission
    task = cls(M, NET, first + i, [NAMES[i % 5]])
    return task.run()


def run(workers, resume, checked=True, holdout=False):
    first = HOLDOUT if holdout else FIRST
    global M, NET
    code = signature(checked)
    folder = inside(".tmp/whole_bench_" + code[:16] + ("_holdout" if holdout else ""))
    folder.mkdir(exist_ok=True)
    rows = {}
    pending = []
    for i in range(COUNT):
        path = inside(folder / f"{i}.json")
        if resume and path.exists():
            old = json.loads(path.read_text())
            row = old["row"]
            if (
                old["code"] == code
                and row["seed"] == first + i
                and row["order"] == [NAMES[i % 5]]
                and row["layout"] == random_table(first + i, NAMES[i % 5])
            ):
                rows[i] = row
                continue
        pending.append(i)
    if pending:
        # Linux worker processes share read-only mesh/weight pages. There is
        # no existing GL context or active camera thread at the fork point.
        NET = Detector()
        M = model()
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            work = {pool.submit(job, i, checked, first): i for i in pending}
            for f in as_completed(work):
                i = work[f]
                row = rows[i] = f.result()
                write(folder / f"{i}.json", dict(code=code, row=row))
                print(
                    len(rows),
                    row["seed"],
                    row["order"][0],
                    row["legs"][0].get("plan", {}).get("edge"),
                    row["success"],
                    row["reason"] or "-",
                    row["collision"],
                    flush=True,
                )
    if code != signature(checked):
        raise RuntimeError("Changed simulation source. Restart the evaluation.")
    rows = [rows[k] for k in range(COUNT)]
    stats = summary(rows)
    data = dict(signature=code, first_seed=first, summary=stats, trials=rows)
    write(
        "outputs/reports/v21_"
        + ("holdout" if holdout else "evaluation" if checked else "baseline")
        + ".json",
        data,
    )
    print(json.dumps(stats, indent=2))
    return stats["passed"] >= 90


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    parser.add_argument(
        "--baseline", action="store_true", help="Reproduce the earlier ray-clearance ablation"
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Score the frozen planner on an independent set of 100 new layouts",
    )
    args = parser.parse_args()
    if args.holdout and args.baseline:
        parser.error("Holdout uses the final planner")
    guard()
    if not run(args.workers, args.resume, not args.baseline, args.holdout):
        raise SystemExit(1)
