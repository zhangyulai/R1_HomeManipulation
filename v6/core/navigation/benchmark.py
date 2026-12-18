"""Freeze cases, execute full MuJoCo missions and retain failures and all scoring inputs."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, multiprocessing, traceback, gc
from time import sleep
import cv2
import numpy as np
from scripts.safety import inside, guard
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from autonomy.benchmark import digest as canonical
from field.evaluation import _TRIM
from v5.benchmark import score
from v51 import revisit, survey, world, holdout, benchmark
from vision.yolo import Detector
from .layouts import plan, report
from .mission import Mission


def protocol():
    cases = plan()["cases"]
    sources = ["v52/" + x + ".py" for x in ("mission", "layouts", "benchmark")] + [
        "v51/" + x + ".py" for x in ("stream", "cloud", "holdout", "wide")
    ]
    return dict(
        starts=digest(report("starts")),
        cases=cases,
        dependency=canonical(benchmark.protocol()),
        source={k: digest(k) for k in sources},
        maps={
            str(s): dict(
                map=digest(holdout.atlas(s)),
                catalog=digest(holdout.atlas(s).parent / "furniture.json"),
                observations=digest(
                    survey.report(holdout.SOURCES.get(s, "map") + "_" + str(s))
                ),
            )
            for s in world.SCENES
        },
        policy="A random accessible 4cm cell, 54cm static/rail margin, displacement >=64cm, full heading. Initial placement only, local RGB-D and odometry thereafter. For the first trial of each room the first three exposures are unavailable to the matcher. All failures count.",
        thresholds=dict(
            xy_mm=50,
            yaw_deg=3,
            localization=0.95,
            navigation=0.95,
            delivery=0.90,
            crossing=0.95,
        ),
    )


def assess(r):
    revisit.assess(r)
    if not r["localized"]:
        return "localization: " + str(r.get("physical_reason") or "out of tolerance")
    if not r["map_loaded"]:
        return "missing registration"
    if r["spawn"]["backoff_m"] != 0:
        return "initial placement shifted"
    return score(
        dict(
            r,
            success=r["physical_success"],
            reason=r["physical_reason"],
            map_loaded=False,
        )
    )


def summarize(rows):
    def nav(r):
        return bool(
            r["localized"]
            and not r.get("collision")
            and not r.get("fall")
            and any(
                e["state"] == "ALIGN_TABLE_B" and e["ok"] for e in r.get("events", [])
            )
        )

    def stats(values):
        if not values:
            return {}
        return dict(
            zip(
                ["min", "median", "p95", "max"],
                np.percentile(values, [0, 50, 95, 100]).tolist(),
            ),
            mean=float(np.mean(values)),
        )

    good = [r for r in rows if r["success"]]
    loc = [r for r in rows if r["localized"]]
    crossings = [x for r in rows for x in r.get("guarded_crossings", [])]
    recovery = [r for r in rows if r["hide_first"]]

    def group(rs):
        return dict(
            n=len(rs),
            localized=sum(bool(r["localized"]) for r in rs),
            navigation=sum(map(nav, rs)),
            passed=sum(r["success"] for r in rs),
        )

    return dict(
        **group(rows),
        recovery=group(recovery),
        crossings=len(crossings),
        safe_crossings=sum(c["success"] for c in crossings),
        empty_crossings=sum(not c["loaded"] for c in crossings),
        more_than_one_table=sum(
            bool(r.get("legs") and len(r["legs"][0]["visited"]) > 1) for r in rows
        ),
        found=sum(bool(r.get("legs") and r["legs"][0].get("survey")) for r in rows),
        by_room={
            str(s): group([r for r in rows if r["seed"] == s]) for s in world.SCENES
        },
        by_object={
            o: group([r for r in rows if r["order"] == [o]])
            for o in sorted(set(r["order"][0] for r in rows))
        },
        failures=[(r["key"], r["reason"]) for r in rows if not r["success"]],
        incidents={
            k: sum(bool(r.get(k)) for r in rows)
            for k in ("collision", "fall", "dropped", "warnings", "exception")
        },
        steps=sum(r.get("steps", 0) for r in rows),
        views=sum(r.get("views", 0) for r in rows),
        displacement_m=stats([r["case"]["distance"] for r in rows]),
        xy_mm=stats([r["pose_error"]["xy_mm"] for r in loc]),
        yaw_deg=stats([r["pose_error"]["yaw_deg"] for r in loc]),
        registration_s=stats([r["registration"]["t"] for r in loc]),
        placement_mm=stats([r["legs"][0]["placement_mm"] for r in good]),
        arms=dict(Counter(r["legs"][0]["side"] for r in good)),
    )


def run_case(c, net, controller=Mission, verbose=False):
    seed, key = c["seed"], c["key"]
    cv2.setRNGSeed(key)
    hide = 3 if key % 10 == 0 else 0
    try:
        t = controller(seed, c["order"], net, np.array(c["pose"]), verbose)
        t.hide_first = hide
        r = survey.clean(t.run())
        del t
        r.update(physical_success=r["success"], physical_reason=r["reason"])
        r["reason"] = assess(r)
        r["success"] = r["reason"] is None
    except Exception as exc:
        r = dict(
            seed=seed,
            order=c["order"],
            success=False,
            reason=str(exc) or "exception",
            exception=traceback.format_exc(),
            localized=False,
            hide_first=hide,
        )
    r.update(case=c, key=key)
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)
    return r


def worker(c, signature, folder):
    path = inside(folder / f"{c['key']}.json")
    if path.exists():
        data = read_json(path)
        require(
            data["signature"] == signature
            and data["row"]["case"] == c
            and data["digest"] == canonical(data["row"]),
            "cache mismatch",
        )
        return data["row"]
    r = run_case(c, NET)
    write(path, dict(signature=signature, digest=canonical(r), row=r))
    return r


def main():
    global NET
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()
    guard()
    cv2.setNumThreads(1)
    proto = protocol()
    if not report("plan").exists():
        write(report("plan"), proto)
    require(read_json(report("plan")) == proto, "changed benchmark")
    sig = canonical(proto)
    print("LOCKED", sig, flush=True)
    folder = inside(".tmp/v52/" + sig[:20])
    folder.mkdir(exist_ok=True)
    NET = Detector()
    output = {}
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [
            pool.submit(worker, c, sig, folder) for c in proto["cases"][: args.limit]
        ]
        for job in as_completed(jobs):
            r = job.result()
            output[r["key"]] = r
            print(
                len(output),
                r["key"],
                r["localized"],
                r["success"],
                r.get("duration_s"),
                r["reason"],
                flush=True,
            )
    if len(output) == 100:
        rows = [output[c["key"]] for c in proto["cases"]]
        require(protocol() == proto, "changed controller")
        data = survey.clean(
            dict(
                signature=sig,
                trials=rows,
                trials_sha256=canonical(rows),
                summary=summarize(rows),
            )
        )
        write(report("evaluation"), data)
        print(data["summary"], flush=True)


if __name__ == "__main__":
    main()
