"""Locked independent test. Does not discard or replace unsuccessful resets."""

import argparse, traceback, secrets
import numpy as np
import cv2
from v51.survey import clean
from . import lock, mission
from .lock import canonical
from .homes import path, guard, read_json, write, require, release, digest
from .draw import draw


def sources():
    extra = ["v54/" + n + ".py" for n in ("draw", "mission", "blind")] + [
        "checkpoints/leg_policy.npz",
        "checkpoints/tabletop_yolo.pt",
    ]
    return {**lock.dependencies(), **{p: digest(p) for p in extra}}


def register():
    f = path("blind_plan")
    if not f.exists():
        spec = lock.lock()
        p = dict(
            random=secrets.randbits(40),
            sources=sources(),
            survey_plan=canonical(spec),
            homes=spec["homes"],
            method="10 frozen first-visit maps, each used by 10 new independent R1 resets. Maps from the first run only even if post-delivery surveying failed. No later maps, corrections, warm starts or replacements. Uniform without replacement on the 4cm connected safe component (58cm static and swept-lane clearances, >=64cm from the entrance). Uniform yaw. Five labels twice per layout. 50 visitors, 50 chairs with independent phases. Shift the receiver after lift. No access to mask or pose from navigation.",
            metrics="Include all 100 in the denominator. Apply V5.3 scoring, plus an uninterrupted 500Hz robot and pedestrian contact check. Search requires a matching target in the survey from this session. Recovery = successes after each scheduled blackout or miss / 40 scheduled events, including those never reached. Report withheld recognition frames separately.",
            thresholds=dict(
                search=0.98,
                delivery=0.95,
                recovery=0.95,
                coverage=0.98,
                falls=0,
                person_contacts=0,
            ),
        )
        write(f, p)
    p = read_json(f)
    require(
        p["sources"] == sources() and p["survey_plan"] == canonical(lock.lock()),
        "frozen code mismatch",
    )
    return p


def sample(p):
    file = path("starts")
    if not file.exists():
        masks = []
        cases = []
        for h in p["homes"]:
            mask, rows = draw(h, p["random"], lock.key(h))
            masks.append(mask)
            cases.extend(rows)
            release()
        write(file, dict(plan=canonical(p), cases=cases, masks=masks))
    data = read_json(file)
    require(
        data["plan"] == canonical(p) and len(data["cases"]) == 100, "test set mismatch"
    )
    return data


def found(r):
    return any(
        l.get("survey", {}).get("label") == r["order"][0]
        for l in r.get("legs", [])
        if l.get("survey")
    )


def summarize(rows):
    def counts(items):
        return dict(
            n=len(items),
            passed=sum(r["success"] for r in items),
            found=sum(found(r) for r in items),
        )

    def count(k):
        return sum(bool(r.get(k)) for r in rows)

    def by(k):
        return {
            str(x): counts([r for r in rows if r["case"][k] == x])
            for x in sorted(set(r["case"][k] for r in rows))
        }

    passes = [ev for r in rows for ev in r.get("guarded_crossings", [])]
    loss = [r for r in rows if r["case"]["loss"]]
    retry = [r for r in rows if r["case"]["miss"]]
    a = sum(
        r["success"] and any(e["recovered"] for e in r["tracking_faults"]) for r in loss
    )
    b = sum(r["success"] and r["servo"]["retries"] >= 1 for r in retry)
    placed = [r["legs"][0]["placement_mm"] for r in rows if r["success"]]
    return clean(
        dict(
            **counts(rows),
            by_actor=by("kind"),
            by_layout=by("index"),
            by_label={
                o: counts([r for r in rows if r["order"] == [o]])
                for o in sorted(set(r["order"][0] for r in rows))
            },
            placement_mean_mm=np.mean(placed) if placed else None,
            failures=[[r["key"], r["reason"]] for r in rows if not r["success"]],
            collision=count("collision"),
            falls=count("fall"),
            dropped=count("dropped"),
            localized=count("localized"),
            integrations=sum(r.get("steps", 0) for r in rows),
            monitored=sum(r.get("person_audit", {}).get("samples", 0) for r in rows),
            visitor_step_contacts=sum(
                r.get("person_audit", {}).get("contact_steps", 0) for r in rows
            ),
            exceptions=count("exception"),
            crossings=len(passes),
            crossed=sum(x["success"] for x in passes),
            blackout=[a, len(loss)],
            regrasp=[b, len(retry)],
            recovery=[a + b, len(loss) + len(retry)],
            withheld=counts([r for r in rows if r["case"]["hide"]]),
            relocated=counts([r for r in rows if r["case"]["move_can"]]),
            changes=sum(bool(r.get("receiver", {}).get("changes")) for r in rows),
            views=sum(r.get("views", 0) for r in rows),
            seconds=sum(r.get("duration_s", 0) for r in rows)
        )
    )


def rowpath(c):
    return path("blind_" + str(c["key"]))


def read(h, c, sig):
    d = read_json(rowpath(c))
    r = d["row"]
    require(
        d["signature"] == sig
        and r["case"] == c
        and d["sha256"] == canonical(r)
        and d["first_sha256"] == digest(path(lock.key(h))),
        "stale trial",
    )
    return r


def one(h, c, sig):
    name = path(lock.key(h))
    require(name.exists(), "wait for map")
    if not rowpath(c).exists():
        first = digest(name)
        try:
            row = mission.run(h, c, lock.NET)
        except Exception as ex:
            row = dict(
                success=False,
                reason=str(ex),
                exception=traceback.format_exc(),
                case=c,
                home=h,
                key=c["key"],
                seed=c["seed"],
                order=c["order"],
                localized=False,
            )
        require(digest(name) == first, "map report changed")
        write(
            rowpath(c),
            dict(signature=sig, first_sha256=first, sha256=canonical(row), row=row),
        )
        release()
    row = read(h, c, sig)
    return (
        c["key"],
        row["success"],
        row["reason"],
        row.get("duration_s"),
        row.get("collision", [])[:1],
    )


def seal(p, s):
    require(p == register() and s == sample(p), "changed plan")
    sig = canonical(s)
    rows = [read(p["homes"][c["index"]], c, sig) for c in s["cases"]]
    result = dict(
        plan=canonical(p),
        starts=sig,
        rows_sha256=canonical(rows),
        summary=summarize(rows),
    )
    f = path("evaluation")
    if not f.exists():
        write(f, result)
    require(result == read_json(f), "summary changed")
    print(result["summary"], flush=True)


if __name__ == "__main__":
    guard()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--ready",
        action="store_true",
        help="process all available maps only, for pipelining",
    )
    args = parser.parse_args()
    p = register()
    print("LOCK", canonical(p), flush=True)
    s = sample(p)
    print("STARTS", canonical(s), flush=True)
    if not args.prepare:
        jobs = [
            (p["homes"][c["index"]], c, canonical(s))
            for c in s["cases"]
            if not rowpath(c).exists() and (not args.ready or path(c["map"]).exists())
        ]
        if jobs:
            lock.execute(jobs, args.workers, one)
        if all(rowpath(c).exists() for c in s["cases"]):
            seal(p, s)
