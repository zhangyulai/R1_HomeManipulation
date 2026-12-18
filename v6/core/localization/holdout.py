"""Additional controlled wide-camera test, independent positions, finalized atlases."""
import gc
from unittest.mock import patch
import cv2
from scripts.safety import guard, inside
from scripts.check_media import require, digest, read_json
from tasks.tabletop_cli import write
from . import wide
from .survey import report

RANDOM = 67593041
SOURCES = {8512: "corner", 8513: "interior", 8515: "corner", 8517: "corner"}
PLAN, OUTPUT = report("holdout_plan"), report("holdout")


def atlas(seed):
    if seed in SOURCES:
        return inside(f"outputs/maps/v51_{SOURCES[seed]}_{seed}/atlas.npz")
    return inside(f"outputs/maps/v51_{seed}/atlas.npz")


def protocol():
    paths = list(read_json(report("wide"))["code_sha256"]) + ["v51/holdout.py"]
    sig = dict(random=RANDOM, initial_plan=digest(wide.PLAN),
               source={f: digest(f) for f in paths}, sources={str(k):v for k,v in SOURCES.items()})
    if PLAN.exists():
        data = read_json(PLAN)
        require(all(data[k] == v for k,v in sig.items()), "holdout settings changed")
        return data
    apartments = []
    with patch.object(wide, "RANDOM", RANDOM):
        for seed in wide.world.SCENES:
            g = wide.sample_plan(seed)
            label = f"{SOURCES.get(seed, 'map')}_{seed}"
            survey = read_json(report(label))
            g.update(atlas_sha256=digest(atlas(seed)), survey=label)
            require(survey["map_sha256"]["atlas.npz"] == g["atlas_sha256"] and survey["success"], label)
            for x in g["starts"]:
                x["id"] += 1000000
            apartments.append(g)
            print("Planned", label, flush=True)
            gc.collect()
    data = dict(**sig, apartments=apartments, protocol="New random draw after survey revisions. Same apartments and wide-camera protocol. No walking or physical control.")
    write(PLAN, data)
    return data


def check(data):
    for g in data["apartments"]:
        require(digest(atlas(g["seed"])) == g["atlas_sha256"], "reference changed")
    r = read_json(OUTPUT)
    rows = r["trials"]
    starts = [s for a in data["apartments"] for s in a["starts"]]
    require(r["plan_sha256"] == digest(PLAN) and len(rows) == len(starts) == 100 and
            r["summary"] == wide.summary(rows), "invalid holdout")
    for s, row in zip(starts, rows, strict=True):
        options = [a["candidate"] for a in row["attempts"] if a["candidate"]
                   and a["candidate"]["confidence"] >= wide.CONF and a["candidate"]["views"] >= 2]
        first = options[0] if options else None
        require(first or row["reason"] in ("nonfloor_contact", "unconfirmed"), "missing reason")
        scored = wide.assess(s, first, row["attempts"], None if first else row["reason"])
        require(all(row[k] == v for k,v in scored.items()), "invalid match")
    return r["summary"]


def main():
    guard()
    cv2.setNumThreads(1)
    data = protocol()
    if not OUTPUT.exists():
        rows = []
        with patch.object(wide,"RANDOM",RANDOM), patch.object(wide,"atlas_path",atlas):
            for group in data["apartments"]:
                rows.extend(wide.evaluate(group))
                gc.collect()
        write(OUTPUT, dict(plan_sha256=digest(PLAN), trials=rows, summary=wide.summary(rows)))
    print(check(data), flush=True)


if __name__ == "__main__":
    main()
