"""Precommit worlds, poses and code. Retain failures, incomplete rollouts and exceptions."""

import argparse, traceback
from .provenance import validate
import numpy as np
from scripts.safety import guard, inside
from .house import path, read_json, write, canonical, require, digest, release, clean
from v54 import lock
from v54.blind import found
from . import reset, trial, coverage


def protocol(start=False):
    """Resume only the original committed V6 resets and controller bundle."""
    p = validate("protocol")
    f = path("plan")
    plan = read_json(f)
    require(
        plan["protocol"] == canonical(p)
        and len(plan["cases"]) == 100
        and len(plan["surveys"]) == 10,
        "wrong plan",
    )
    require(
        len({tuple(c["pose"]) for c in plan["cases"]}) == 100
        and len({c["seed"] for c in plan["cases"]}) == 10,
        "sampling error",
    )
    return plan


def name(c):
    return ("floor_" if c["kind"] == "cart" else "trial_") + str(c["key"])


def read(c, sig):
    key = name(c)
    r = read_json(path(key))
    if c["kind"] != "cart":
        require(
            r["sha256"] == canonical(r["row"]) and r["protocol"] == sig, "corrupt trial"
        )
        r = r["row"]
    else:
        require(r["protocol"] == sig, "corrupt survey")
    require(r["case"] == c, "wrong case")
    return r


def one(c, sig):
    key = name(c)
    if not path(key).exists():
        try:
            if c["kind"] == "cart":
                coverage.check(c, lock.NET, key, sig)
            else:
                row = trial.simulate(c, lock.NET)
                write(path(key), dict(protocol=sig, row=row, sha256=canonical(row)))
        except Exception as e:
            row = dict(
                case=c,
                key=c["key"],
                reason=str(e),
                seed=c["seed"],
                order=c["order"],
                success=False,
                exception=traceback.format_exc(),
                protocol=sig,
            )
            if path(key).exists():
                raise
            write(
                path(key),
                (
                    row
                    if c["kind"] == "cart"
                    else dict(row=row, sha256=canonical(row), protocol=sig)
                ),
            )
        release()
    r = read(c, sig)
    return (
        c["key"],
        r["success"],
        r["reason"],
        r.get("duration_s"),
        r.get("coverage", {}).get("free_recall"),
        sum(len(x["missing"]) for x in r.get("finger_tests", [])),
        r.get("collision", [])[:1],
    )


def metrics(rows):
    good = [r for r in rows if r["success"]]
    probs = [r for r in rows if r["case"]["miss"]]

    def subset(group):
        return [sum(x["success"] for x in group), len(group)]

    def windows(phase):
        checks = [
            e for r in rows for e in r.get("finger_tests", []) if e["phase"] == phase
        ]
        return dict(
            windows=len(checks),
            samples=sum(q["count"] for q in checks),
            gaps=sum(len(q["missing"]) for q in checks),
            affected=[
                r["key"]
                for r in rows
                if any(
                    q["missing"] and q["phase"] == phase
                    for q in r.get("finger_tests", [])
                )
            ],
        )

    data = dict(
        n=len(rows),
        passed=len(good),
        found=sum(found(r) for r in rows),
        recovery=[
            sum(r["success"] and r["servo"]["retries"] > 0 for r in probs),
            len(probs),
        ],
        by_layout=[
            subset([x for x in rows if x["case"]["index"] == k]) for k in range(10)
        ],
        by_object={
            k: subset([x for x in rows if x["order"] == [k]]) for k in reset.TARGETS
        },
        failures=[[r["key"], r["reason"]] for r in rows if not r["success"]],
        steps=sum(r.get("steps", 0) for r in rows),
        monitor=sum(r.get("person_audit", {}).get("samples", 0) for r in rows),
        guest_contacts=sum(
            r.get("person_audit", {}).get("contact_steps", 0) for r in rows
        ),
        crossings=sum(len(r.get("guarded_crossings", [])) for r in rows),
        empty_returns=sum(len(r.get("transfers", [])) for r in rows),
        placement_mm=(
            float(np.mean([r["legs"][0]["placement_mm"] for r in good]))
            if good
            else None
        ),
        carry_m=sum(r["legs"][0]["carry_m"] for r in good),
        arms={
            s: sum(r["legs"][0]["side"] == s for r in good) for s in ["left", "right"]
        },
        closing=windows("CLOSE_GRIPPER"),
        release=windows("RELEASE_CAN"),
        **{
            k: sum(bool(r.get(k)) for r in rows)
            for k in ("fall", "dropped", "exception", "collision", "warnings")
        }
    )
    return clean(data)


def result(p):
    sig = canonical(p)
    rows = [read(c, sig) for c in p["cases"]]
    floors = [read(c, sig) for c in p["surveys"]]
    rates = [q.get("coverage", {}).get("free_recall", 0.0) for q in floors]
    area = [q.get("coverage", {}) for q in floors]
    return dict(
        protocol=sig,
        rows_digest=canonical(rows),
        survey_digest=canonical(floors),
        summary=metrics(rows),
        coverage=dict(
            rates=rates,
            complete=sum(q["success"] and q["assessment"] is None for q in floors),
            over98=sum(d >= 0.98 for d in rates),
            marked=sum(x.get("marked_free", 0) for x in area),
            total=sum(x.get("total", 0) for x in area),
        ),
    )


if __name__ == "__main__":
    guard()
    a = argparse.ArgumentParser()
    a.add_argument("--start", action="store_true")
    a.add_argument("--workers", type=int, default=3)
    a.add_argument(
        "--group", choices=["surveys", "cases", "all", "none"], default="all"
    )
    a.add_argument("--range", nargs=2, type=int, default=[0, 110])
    args = a.parse_args()
    p = protocol(args.start)
    sig = canonical(p)
    print("LOCK", sig, flush=True)
    alljobs = p["surveys"] + p["cases"]
    seq = alljobs if args.group == "all" else p.get(args.group, [])
    jobs = [(c, sig) for c in seq[slice(*args.range)] if not path(name(c)).exists()]
    if jobs:
        lock.execute(jobs, args.workers, one)
    if all(path(name(c)).exists() for c in alljobs):
        require(protocol() == p, "changed plan")
        summary = result(p)
        f = path("results")
        if not f.exists():
            write(f, summary)
        require(read_json(f) == summary, "changed outcome")
        print(summary, flush=True)
