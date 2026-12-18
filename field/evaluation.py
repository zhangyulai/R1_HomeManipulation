"""Frozen 300-case V4 evaluation with separate pilot results and per-case recovery.

python -m field.evaluation --workers 4 --resume
python -m field.evaluation --pilot --count 15 --start 900000
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import gc
import hashlib
import json
import multiprocessing as mp
import traceback

from autonomy.benchmark import _canonical, _stats, digest, summary
from scripts.safety import ROOT, guard, inside
from tasks.tabletop_cli import write
from vision.yolo import Detector, NAMES, WEIGHTS
from . import mission, objects
from .rig import settings

START, COUNT = 2260500, 300
PILOT_START, PILOT_COUNT = 900000, 15
REPORTS = "outputs/reports"
CACHE = ".tmp/field"
NET = None
_TRIM = getattr(ctypes.CDLL(None), "malloc_trim", None)

# Only mission dependencies enter the control fingerprint. In particular, changes
# to the CLI, media renderer and scoring pages cannot invalidate a frozen mission.
_MODULES = {
    "field": "mission localization navigation objects perception planes scene rig",
    "autonomy": "mission mapping navigation perceive scene surfaces tables",
    "whole_table": "mission motion planning protection skills survey world",
    "controllers": "arm_ik gripper locomotion whole_body",
    "simulation": "cola environment home_visuals house scene_builder tabletop",
    "tasks": "can_transport state_machine tabletop",
    "manipulation": "skills tabletop",
    "navigation": "planner",
    "training": "policy",
    "vision": "camera detector guidance tabletop yolo",
}


def signature():
    """Hash source, configuration, learned weights and resolved MJCF inputs."""
    files = {f"{folder}/{name}.py" for folder, group in _MODULES.items() for name in group.split()}
    files.update(
        f"configs/{name}.yaml"
        for name in ("camera", "gripper", "locomotion", "scene", "task", "training")
    )
    files.update(
        (
            WEIGHTS,
            "checkpoints/leg_policy.npz",
            "assets/robots/r1/r1.xml",
            "assets/furniture/library.json",
        )
    )
    # Include meshes and textures actually used by the five-class benchmark.
    for asset in objects.build_props(NAMES).findall("asset/*"):
        for key, value in asset.attrib.items():
            if key.startswith("file"):
                files.add(inside(value).relative_to(ROOT).as_posix())
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(inside(path).read_bytes()).digest())
    return h.hexdigest()


def protocol(start=START, count=COUNT, pilot=False):
    return dict(
        control_sha256=signature(),
        driver_sha256=digest(
            {
                path: hashlib.sha256(inside(path).read_bytes()).hexdigest()
                for path in ("field/evaluation.py", "autonomy/benchmark.py")
            }
        ),
        pilot=pilot,
        start=start,
        count=count,
        target_cycle=list(NAMES),
        goal="strictly above 90 percent over all 300" if not pilot else None,
        cases=[
            dict(seed=start + i, target=NAMES[i % len(NAMES)], **settings(start + i))
            for i in range(count)
        ],
    )


def execute(seed, target):
    task = mission.Mission(seed, [target], NET)
    row = task.run()
    if row["seed"] != seed or row["order"] != [target] or type(row["success"]) is not bool:
        raise ValueError("Unexpected mission identity or result")
    leg = row["legs"][0] if row["legs"] else {}
    cfg = settings(seed)
    if row.get("settings", cfg) != cfg:
        raise ValueError("Unexpected disturbance settings")
    row.update(
        target=target,
        side=leg.get("side"),
        placement_mm=leg.get("placement_mm"),
        settings=cfg,
        source=task.source,
        sensor_frames=task.vision.sensor.n,
    )
    return json.loads(_canonical(row))


def trial(case):
    seed, target = case["seed"], case["target"]
    try:
        return execute(seed, target)
    except Exception as exc:
        # A failed mission remains in the denominator. Process death propagates
        # to the parent so the remaining cases can be resumed after a restart.
        return dict(
            seed=seed,
            order=[target],
            target=target,
            side=None,
            source=None,
            placement_mm=None,
            settings=settings(seed),
            success=False,
            reason=f"{type(exc).__name__}: {exc}",
            benchmark_exception=traceback.format_exc(),
        )
    finally:
        # Drop cyclic observer/controller graphs and return large native arenas
        # between independently compiled houses. NET is intentionally retained.
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)


def aggregate(rows, pilot=False):
    stats = summary(rows)
    for key, label in (
        ("level", lambda r: str(r["settings"]["level"])),
        ("speed", lambda r: "fast" if r["settings"]["speed_scale"] > 1.0 else "slow"),
    ):
        groups = {}
        for r in rows:
            group = groups.setdefault(label(r), dict(n=0, passed=0))
            group["n"] += 1
            group["passed"] += int(r["success"])
        stats["by_" + key] = groups
    passed = [r for r in rows if r["success"]]
    for key in ("localization_max_mm", "localization_rms_mm"):
        stats["successful"][key] = _stats(passed, key)
    stats["meets_goal"] = not pilot and len(rows) == COUNT and stats["passed"] > COUNT * 0.9
    return stats


def _validate(row, case):
    if (
        row["seed"] != case["seed"]
        or row["target"] != case["target"]
        or row["order"] != [case["target"]]
        or type(row["success"]) is not bool
        or row["settings"] != settings(case["seed"])
    ):
        raise RuntimeError(f"Trial does not match locked case {case['seed']}")


def _load(path, sig, case):
    record = json.loads(path.read_text())
    row = record["row"]
    if record["sig"] != sig or digest(row) != record["digest"]:
        raise RuntimeError(f"Damaged or mismatched cache at {path}")
    _validate(row, case)
    return row


def run(*, workers=4, resume=False, pilot=False, count=None, start=None):
    global NET
    pilot = pilot or count not in (None, COUNT) or start not in (None, START)
    if start is None:
        start = PILOT_START if pilot else START
    if count is None:
        count = PILOT_COUNT if pilot else COUNT
    if workers < 1 or count < 1 or start < 0:
        raise ValueError("Invalid worker count, case count or seed")
    plan = protocol(start, count, pilot)
    sig = digest(plan)
    folder = inside(CACHE) / ("v4_" + ("pilot_" if pilot else "evaluation_") + sig[:20])
    inside(folder).mkdir(parents=True, exist_ok=True)
    output = folder if pilot else inside(REPORTS)
    lock = inside(output / "v4_plan.json")
    report_path = inside(output / "v4_evaluation.json")
    if lock.exists():
        if json.loads(lock.read_text()) != plan:
            raise RuntimeError("Existing V4 preregistration differs; results were left untouched")
    else:
        write(lock, plan)

    # Read cached rows only to verify them before forking. Reopen all records
    # in plan order after the workers exit, keeping parent memory bounded.
    jobs = []
    for case in plan["cases"]:
        p = inside(folder / f"{case['seed']}.json")
        if resume and p.exists():
            _load(p, sig, case)
        else:
            jobs.append((case, p))
    done = count - len(jobs)
    print("LOCK", sig, "pilot" if pilot else "formal", done, "resumed", folder, flush=True)
    if jobs:
        # Linux fork shares the CPU network before any camera/EGL context exists.
        NET = Detector()
        gc.collect()
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=mp.get_context("fork")
        ) as pool:
            tasks = {pool.submit(trial, case): (case, p) for case, p in jobs}
            for future in as_completed(tasks):
                case, p = tasks.pop(future)
                row = future.result()
                _validate(row, case)
                write(p, dict(sig=sig, digest=digest(row), row=row))
                done += 1
                print(
                    f"{done}/{count}",
                    row["seed"],
                    row["target"],
                    "PASS" if row["success"] else "FAIL",
                    row["reason"] or "-",
                    flush=True,
                )
    if protocol(start, count, pilot) != plan or json.loads(lock.read_text()) != plan:
        raise RuntimeError("V4 inputs changed while evaluating")
    rows = [_load(inside(folder / f"{c['seed']}.json"), sig, c) for c in plan["cases"]]
    report = dict(
        signature=sig,
        control_sha256=plan["control_sha256"],
        pilot=pilot,
        trials_sha256=digest(rows),
        summary=aggregate(rows, pilot),
        trials=rows,
    )
    write(report_path, report)
    print(
        "passed",
        report["summary"]["passed"],
        "of",
        count,
        report["summary"]["by_level"],
        report_path,
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="Use isolated pilot outputs and seeds")
    ap.add_argument(
        "--start", type=int, help="Inclusive first seed; custom ranges imply pilot mode"
    )
    ap.add_argument("--count", type=int, help="Number of cases; custom ranges imply pilot mode")
    args = ap.parse_args()
    guard()
    run(**vars(args))


if __name__ == "__main__":
    main()
