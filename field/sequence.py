"""Separate fixed sample of three consecutive deliveries. Do not pool with the single-item trials."""

import json, traceback, gc, hashlib
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from vision.yolo import Detector
from autonomy.benchmark import digest
from . import evaluation, mission
from .rig import settings

ORDERS = (
    ("can", "bottle", "apple"),
    ("bottle", "box", "cup"),
    ("cup", "apple", "can"),
    ("apple", "can", "box"),
    ("box", "cup", "bottle"),
)
START = 3261000


def plan():
    return dict(
        control_sha256=evaluation.signature(),
        driver_sha256=hashlib.sha256(
            inside("field/sequence.py").read_bytes()
        ).hexdigest(),
        cases=[
            dict(
                seed=START + i, order=list(ORDERS[i % 5]), settings=settings(START + i)
            )
            for i in range(15)
        ],
    )


def summarize(rows):
    n = len(rows)
    levels = {}
    for r in rows:
        v = levels.setdefault(str(r["settings"]["level"]), dict(passed=0, n=0))
        v["n"] += 1
        v["passed"] += int(r["success"])
    passed = sum(r["success"] for r in rows)
    return dict(
        n=n,
        passed=passed,
        rate=passed / n,
        completed=sum(r.get("completed", 0) for r in rows),
        scheduled_items=3 * n,
        steps=sum(r.get("steps", 0) for r in rows),
        by_level=levels,
        failures=[
            dict(seed=r["seed"], completed=r.get("completed", 0), reason=r["reason"])
            for r in rows
            if not r["success"]
        ],
    )


def run():
    guard()
    p = plan()
    lock = inside("outputs/reports/v4_sequence_plan.json")
    if lock.exists() and p != json.loads(lock.read_text()):
        raise ValueError("sequence protocol changed")
    if not lock.exists():
        write(lock, p)
    sig = digest(p)
    folder = inside(".tmp/field/sequence_" + sig[:20])
    folder.mkdir(exist_ok=True)
    net = None
    rows = []
    for c in p["cases"]:
        seed = c["seed"]
        out = inside(folder / f"{seed}.json")
        if out.is_file():
            cached = json.loads(out.read_text())
            r = cached["row"]
            if cached["sig"] != sig or digest(r) != cached["digest"]:
                raise ValueError("Invalid cache")
        else:
            if net is None:
                net = Detector()
            try:
                r = mission.Mission(seed, c["order"], net).run()
            except Exception as exc:
                r = dict(
                    **c,
                    success=False,
                    completed=0,
                    reason=str(exc),
                    benchmark_exception=traceback.format_exc(),
                )
            write(out, dict(sig=sig, digest=digest(r), row=r))
            gc.collect()
            if evaluation._TRIM is not None:
                evaluation._TRIM(0)
        if any(r[k] != v for k, v in c.items()):
            raise ValueError("Wrong trial")
        rows.append(r)
        print(seed, r["order"], r["completed"], r["success"], r["reason"], flush=True)
    if p != plan():
        raise ValueError("Control changed")
    report = dict(
        signature=sig, trials_sha256=digest(rows), summary=summarize(rows), trials=rows
    )
    write("outputs/reports/v4_sequence.json", report)
    print(report["summary"])


if __name__ == "__main__":
    run()
