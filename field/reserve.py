"""Paired regression of the alternate placement policy on all 15 original sequences."""

import json, hashlib, traceback, gc
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from vision.yolo import Detector
from autonomy.benchmark import digest
from . import packing, sequence, evaluation


def plan():
    base = sequence.plan()
    return dict(
        control_sha256=packing.signature(),
        driver_sha256=hashlib.sha256(
            inside("field/reserve.py").read_bytes()
        ).hexdigest(),
        paired_plan=digest(base),
        cases=base["cases"],
    )


def run():
    guard()
    protocol = plan()
    path = inside("outputs/reports/v4_reserve_plan.json")
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("changed regression inputs")
    if not path.exists():
        write(path, protocol)
    sig = digest(protocol)
    folder = inside(".tmp/field/reserve_" + sig[:20])
    folder.mkdir(exist_ok=True)
    net = None
    rows = []
    for case in protocol["cases"]:
        s = case["seed"]
        f = inside(folder / f"{s}.json")
        if f.exists():
            cached = json.loads(f.read_text())
            r = cached["row"]
            if cached["sig"] != sig or cached["digest"] != digest(r):
                raise ValueError("cache mismatch")
        else:
            if net is None:
                net = Detector()
            try:
                r = packing.PackingMission(s, case["order"], net).run()
            except Exception as exc:
                r = dict(
                    **case,
                    success=False,
                    completed=0,
                    reason=str(exc),
                    benchmark_exception=traceback.format_exc(),
                )
            write(f, dict(sig=sig, digest=digest(r), row=r))
            gc.collect()
            if evaluation._TRIM is not None:
                evaluation._TRIM(0)
        if not all(r[k] == v for k, v in case.items()):
            raise ValueError("mismatched case")
        rows.append(r)
        print(s, r["order"], r["completed"], r["success"], r["reason"], flush=True)
    if protocol != plan():
        raise ValueError("changed policy")
    stats = sequence.summarize(rows)
    write(
        "outputs/reports/v4_reserve.json",
        dict(signature=sig, trials_sha256=digest(rows), summary=stats, trials=rows),
    )
    print(stats)


if __name__ == "__main__":
    run()
