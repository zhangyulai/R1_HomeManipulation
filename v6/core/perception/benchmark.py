"""Pre-registered physical V5.3 trials. Cache successful and unsuccessful outcomes alike."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc, multiprocessing, traceback
import cv2
import numpy as np
from autonomy.benchmark import digest as canonical
from field.evaluation import _TRIM
from scripts.check_media import read_json, require, digest
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from vision.yolo import Detector
from v51 import survey
from v52 import benchmark as prior
from .draw import draw, report
from .mission import build


def protocol():
    sources = [
        "v53/" + s + ".py"
        for s in ("mission", "draw", "benchmark", "traffic", "scene", "wrist")
    ] + [
        "v52/" + s + ".py"
        for s in ("adapt", "adapt_test", "sequence", "retry", "mission")
    ]
    return dict(
        cases=draw()["cases"],
        starts=digest(report("starts")),
        parent=canonical(prior.protocol()),
        sources={s: digest(s) for s in sources},
        thresholds=dict(
            localization=0.99,
            delivery=0.95,
            avoidance=0.98,
            regrasp=0.90,
            coverage=0.98,
            falls=0,
            robot_pedestrian_contacts=0,
        ),
        design="Independent uniform 4cm full-floor grid with 58cm starting clearance, 10 layouts x 10 starts. Each scene has a moving receiver and an independent moving actor or chair. No removal or replacement. Avoidance counted per attempted crossing; report non-arrivals separately. Coverage evaluated on separate cold-start surveys.",
    )


def score(row):
    reason = prior.assess(row)
    if reason:
        return reason
    if not row["servo"]["updates"] or not row["servo"]["closures"]:
        return "wrist feedback absent"
    if row["case"]["loss"] and not any(x["recovered"] for x in row["tracking_faults"]):
        return "missing re-registration"
    if row["case"]["miss"] and not row["servo"]["retries"]:
        return "no retry"
    motion = row["perturbation"]
    if not motion["trigger"] or abs(motion["final_m"] - motion["target_m"]) > 0.012:
        return "receiver failed to move"
    if not any(p["loaded"] for p in row["visitors"]["passes"]):
        return "missing loaded crossing"
    return None


def summarize(rows):
    basic = prior.summarize(rows)

    def group(rs):
        return dict(n=len(rs), passed=sum(q["success"] for q in rs))

    basic.update(
        by_actor={
            k: group([r for r in rows if r["case"]["kind"] == k])
            for k in ("visitor", "chair")
        }
    )
    loaded = [w for r in rows for w in r.get("guarded_crossings", []) if w["loaded"]]
    basic.update(
        loaded_requests=len(loaded),
        loaded_passed=sum(x["success"] for x in loaded),
        loss_cases=group([r for r in rows if r["case"]["loss"]]),
        tracking_recovered=sum(
            any(q["recovered"] for q in r.get("tracking_faults", [])) for r in rows
        ),
        grasp_cases=group([r for r in rows if r["case"]["miss"]]),
        retry_count=sum(r.get("servo", {}).get("retries", 0) for r in rows),
        observed_changes=sum(bool(r.get("receiver", {}).get("changes")) for r in rows),
        activated=sum(
            r.get("perturbation", {}).get("trigger") is not None for r in rows
        ),
        servo_updates=sum(r.get("servo", {}).get("updates", 0) for r in rows),
        alternate=group([r for r in rows if r["case"].get("move_can")]),
    )
    return survey.clean(basic)


def one(c, net):
    key = c["key"]
    cv2.setRNGSeed(key)
    try:
        t = build(c, net)
        r = survey.clean(t.run())
        del t
        r.update(key=key, physical_success=r["success"], physical_reason=r["reason"])
        r["reason"] = score(r)
        r["success"] = r["reason"] is None
    except Exception as ex:
        r = dict(
            seed=c["seed"],
            key=key,
            case=c,
            order=c["order"],
            reason=str(ex),
            exception=traceback.format_exc(),
            hide_first=c["hide"],
            success=False,
            localized=False,
        )
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)
    return survey.clean(r)


def worker(c, folder, sig):
    p = inside(folder / f'{c["key"]}.json')
    if p.exists():
        d = read_json(p)
        require(
            d["signature"] == sig
            and d["row"]["case"] == c
            and d["digest"] == canonical(d["row"]),
            "wrong checkpoint",
        )
        return d["row"]
    r = one(c, NET)
    write(p, dict(signature=sig, digest=canonical(r), row=r))
    return r


def main():
    global NET
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    guard()
    cv2.setNumThreads(1)
    p = protocol()
    if not report("plan").exists():
        write(report("plan"), p)
    require(read_json(report("plan")) == p, "locked plan no longer matches")
    sig = canonical(p)
    folder = inside(".tmp/v53/" + sig[:20])
    folder.mkdir(exist_ok=True, parents=True)
    print("LOCKED", sig, flush=True)
    NET = Detector()
    found = {}
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [pool.submit(worker, c, folder, sig) for c in p["cases"]]
        for job in as_completed(jobs):
            r = job.result()
            found[r["key"]] = r
            print(
                len(found),
                r["key"],
                r["case"]["kind"],
                r["localized"],
                r["success"],
                r.get("duration_s"),
                r["reason"],
                r.get("collision", [])[:1],
                flush=True,
            )
    require(protocol() == p, "controller changed")
    rows = [found[c["key"]] for c in p["cases"]]
    summary = summarize(rows)
    write(
        report("evaluation"),
        dict(
            signature=sig, trials=rows, trials_sha256=canonical(rows), summary=summary
        ),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
