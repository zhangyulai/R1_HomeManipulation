"""Verify the second interleaved schedule from a zero-prior map.
Use the same physical replay and a separate cold-start history check.
"""

from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from scripts.safety import guard, inside
from scripts.check_media import read_json, require, digest
from tasks.tabletop_cli import write
from v41.audit import at
from v53.ten import ORDER
from . import relay_verify as checker, house
from .newrelay import locked, paths, signature


def timeline(row, z):
    incidents = ("collision", "warnings", "reason", "fall", "dropped")
    require(
        row["success"] and not row["localized"] and not any(row[k] for k in incidents),
        "unsafe trial",
    )
    order = locked()["transfers"]
    require(
        row["order"] == order and row["completed"] == len(row["legs"]) == 20,
        "unexpected mission",
    )
    times = z["time"]
    n = len(times)
    require(n == at(row["duration_s"]) + 1 and (n - 1) * 10 == row["steps"], "duration")
    require(abs(times - np.arange(n) / 50).max() < 1e-6, "physical clock gap")
    require(
        all(
            len(data) == n and (data.dtype.kind not in "if" or np.isfinite(data).all())
            for data in z.values()
        ),
        "missing sample",
    )
    # The reset structure assigns initial contact monitoring to the first
    # geometry in ORDER. Randomized task selection starts after free standing.
    activation = at(row["legs"][0]["start_s"]) + 1
    require(
        activation == 34
        and z["phase"][0] == "INIT"
        and (z["phase"][1:activation] == "STAND").all()
        and not z["carry"][:activation].any(),
        "incorrect stand prefix",
    )
    expected = np.array(order)[z["cycle"]]
    expected[:activation] = ORDER[0]
    require(
        np.array_equal(z["label"], np.array(order)[z["cycle"]])
        and np.array_equal(expected, z["target"]),
        "wrong object order",
    )
    require(
        z["cycle"][0] == 0
        and z["cycle"][-1] == 19
        and np.isin(np.diff(z["cycle"]), [0, 1]).all(),
        "cycle gap",
    )
    events = row["events"]
    require(
        events[0]["state"] == "INIT"
        and events[-1]["state"] == "SUCCESS"
        and z["phase"][-1] == "SUCCESS",
        "endpoints",
    )
    last = 0
    for i, e in enumerate(events):
        start, stop = at(e["start"]), at(e["end"])
        require(last == start and start <= stop < n, "state gap")
        require(
            e["ok"] or (e.get("aborted") and events[i + 1]["state"] == "RETRY_GRASP"),
            "invalid event",
        )
        require(
            (z["phase"][start + 1 : min(stop + 1, n - 1)] == e["state"]).all(),
            "wrong phase",
        )
        last = stop
    require(
        last == n - 1 and sum(e["state"] == "INIT" for e in events) == 1,
        "multiple resets",
    )
    require(
        row["views"] == len(row["observations"])
        and all(0 <= at(o["t"]) < n for o in row["observations"]),
        "invalid exposure times",
    )
    return dict(
        samples=n,
        seconds=row["duration_s"],
        physics_steps=row["steps"],
        exposures=row["views"],
        resets=1,
    )


def history(row, prior, final):
    require(not row["map_loaded"] and len(row["inventory"]) == 20, "map or inventory")
    require(not row["registration_attempts"] and row["registration"] is None, "pose")
    require(
        prior.shape == final.shape
        and not np.count_nonzero(prior)
        and np.count_nonzero(final),
        "map cells missing",
    )
    stored = {}
    remembered = 0
    for i, leg in enumerate(row["legs"]):
        snapshot = row["inventory"][i]
        require(leg["index"] == i == snapshot["cycle"], "inventory clock")
        label = leg["label"]
        hits = snapshot["memory"]
        frame = snapshot["frame"]
        exposure = row["observations"][frame]
        if i >= 10 and not leg["reverse"]:
            previous = stored[label]
            require(
                previous["region"] == "kitchen"
                and previous["frame"] == leg["remembered_frame"],
                "missing memory",
            )
            remembered += 1
        item = hits[label]
        require(
            item["observed"] in exposure["objects"]
            and exposure["stage"] == "after_release"
            and item["observed"]["label"] == label
            and exposure["cycle"] == i
            and exposure["target"] == label
            and snapshot["t"] == exposure["t"] == item["at"]
            and item["frame"] == frame,
            "wrong inventory entry",
        )
        require(
            item["at"] < leg["end_s"]
            and item["region"] == ("kitchen" if leg["reverse"] else "lounge"),
            "invalid support",
        )
        stored[label] = item
        require(
            stored == hits and snapshot["known_grid"] > 0,
            "inventory changed without observation",
        )
    return dict(
        updated=len(row["inventory"]),
        remembered=remembered,
        items=len(stored),
        prior_cells=int(np.count_nonzero(prior)),
        final_cells=int(np.count_nonzero(final)),
        map_views=row["map_views"],
    )


def verify(name):
    plan = locked()
    source = read_json(paths(name)[0])
    require(
        source["home"] == plan["home"]
        and source["initial_cells"] == 0
        and source["mode"] == "zero_prior",
        "scenario mismatch",
    )
    require(
        source["inventory_frames"]
        and all(
            f["latest_sample"] <= f["t"] + 0.001 for f in source["inventory_frames"]
        ),
        "acausal point cloud",
    )
    module = SimpleNamespace(locked=locked, timeline=timeline)
    with house.setup(plan["home"]), patch.multiple(
        checker,
        locked=lambda: plan,
        paths=paths,
        signature=signature,
        history=history,
        twenty_verify=module,
    ):
        report = checker.diagnose(name)
    report["dependencies"]["v6/relay_verify.py"] = report["verifier"]
    report["verifier"] = digest("v6/newrelay_verify.py")
    report["home"] = source["home"]
    report["zero_prior"] = True
    return report


if __name__ == "__main__":
    guard()
    p = ArgumentParser()
    p.add_argument("--name", default="main")
    name = p.parse_args().name
    require(name != "plan", "reserved name")
    report = verify(name)
    dest = paths(name)[0]
    dest = inside(dest.with_name(dest.stem + "_verify.json"))
    if not dest.exists():
        write(dest, report)
    require(read_json(dest) == report, "archive changed")
    print(
        "STRICT",
        report["ok"],
        "stable",
        report["stable_release"],
        "zero prior",
        report["zero_prior"],
    )
    require(report["ok"], "strict checks not passed")
