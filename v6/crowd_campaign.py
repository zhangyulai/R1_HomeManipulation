"""Freeze twenty independent interventions, then run every R1 delivery once.

A completed row is never replaced. Pilot data are separate. This is a dedicated
loaded stress test in five pre-existing kitchens, not an exploratory-navigation
benchmark; R1 knows the entry-relative work sector and short aisle direction.
"""

import gc
from argparse import ArgumentParser
from dataclasses import asdict

import cv2

from field.evaluation import _TRIM
from scripts.check_media import digest, require, read_json
from scripts.safety import guard
from tasks.tabletop_cli import write
from v51.survey import clean
from .provenance import validate
from vision.yolo import Detector
from .crowd_trials import target, trace, scene, one

COUNT = 20


def freeze():
    p = validate("crowd_plan")
    cases = clean([asdict(scene.draw(i, p["nonce"])) for i in range(COUNT)])
    require(p["count"] == COUNT and p["cases"] == cases, "changed campaign")
    return p


def name(i):
    return "case_%02d" % i


def read(i, p):
    k = name(i)
    d = read_json(target(k))
    require(
        d["case"] == p["cases"][i] and d["archive"] == digest(trace(k)), "wrong trial"
    )
    return d


def summary(p):
    signatures = []
    rows = []
    for i in range(COUNT):
        d = read(i, p)
        signatures.append(digest(target(name(i))))
        rows.append(d["row"])
    return dict(
        plan=digest(target("plan")),
        rows=signatures,
        n=len(rows),
        deliveries=sum(r["success"] for r in rows),
        steps=sum(r["steps"] for r in rows),
        failed=[i for i, r in enumerate(rows) if not r["success"]],
    )


def run(check=False):
    guard()
    cv2.setNumThreads(1)
    if check:
        require(target("plan").exists(), "no campaign")
    p = freeze()
    print("PLAN", digest(target("plan")), flush=True)
    net = None
    for i in range(COUNT):
        k = name(i)
        if not check and not target(k).exists():
            if net is None:
                net = Detector()
            one(scene.draw(i, p["nonce"]), k, net)
            gc.collect()
            if _TRIM is not None:
                _TRIM(0)
        read(i, p)
    require(p == freeze(), "changed experiment")
    result = summary(p)
    if not check and not target("results").exists():
        write(target("results"), result)
    require(read_json(target("results")) == result, "wrong summary")
    print("RESULTS", {k: v for k, v in result.items() if k != "rows"}, flush=True)
    return p


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
