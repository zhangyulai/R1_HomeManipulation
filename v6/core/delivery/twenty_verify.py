"""Check one continuous twenty-transfer trial from its original event and motor archives.

Every upper/lower contact is reconstructed from the unconstrained free bodies.
Each return trip explicitly changes which support plane is a legitimate destination.
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import mujoco as mj
import numpy as np

from scripts.safety import guard, inside
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write
from v41 import audit
from v41.audit import at, norm
from v51 import survey, world
from v53.ten import ORDER, prep
from .twenty_plan import paths, locked
from .twenty import signature
from v53.ten_verify import replay, leg_check
from v53.wrist_verify import review


def timeline(row, z):
    incidents = ("collision", "warnings", "reason", "fall", "dropped")
    require(
        row["success"] and row["localized"] and not any(row[k] for k in incidents),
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
    require(row["map_loaded"] and len(row["inventory"]) == 20, "map or inventory")
    require(
        len(row["registration_attempts"]) == row["registration"]["exposures"], "pose"
    )
    require(
        prior.shape == final.shape
        and np.count_nonzero(prior)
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
        if i >= 10 and i % 2 == 0:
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


def verify(name="main", full=True):
    guard()
    target, trace = paths(name)
    row = read_json(target)
    expected_source = signature()
    require(row["plan"] == digest(paths("plan")[0]), "plan digest")
    require(
        row["source"] == expected_source and row["trace_sha256"] == digest(trace),
        "input changed",
    )
    require(
        row["seed"] == 8510 and np.array_equal(row["apartment_start"], prep(8510, 0)),
        "wrong physical start",
    )
    reset = world.Reset(row["apartment_start"])
    m = reset.model(row["seed"], ORDER)
    from field.scene import initialize
    from whole_table.world import reset as robot_reset

    start, points, _ = reset.points(row["seed"], ORDER)
    require(
        survey.clean(points) == row["layout"], "unexpected initial object positions"
    )
    r = robot_reset(m, row["seed"], points, ORDER[0], start)
    initialize(m, r.d, row["seed"])
    require(r.friction == row["friction"], "physical material mismatch")
    expected = (r.d.qpos.copy(), r.d.qvel.copy())
    del r
    with np.load(trace, allow_pickle=False) as archive:
        require(
            int(archive["seed"]) == row["seed"] and int(archive["fps"]) == 50,
            "recording keys",
        )
        z = {k: archive[k] for k in audit.ARRAYS}
        commands = archive["commands"]
        memory = history(row, archive["prior_grid"], archive["final_grid"])
    require(
        commands.shape == (row["steps"], m.nu)
        and sha256(commands).hexdigest() == row["physics"]["controls_sha256"],
        "command provenance",
    )
    require(np.array_equal(z["ctrl"][1:], commands[9::10]), "controls not synchronized")
    require(
        all(np.array_equal(z[k][0], v) for k, v in zip(("qpos", "qvel"), expected)),
        "incorrect initial state",
    )
    times = timeline(row, z)
    servo = review(row)
    dynamics = audit.dynamics(m, row, z)
    # reconstruct reinstates the logged friction for all three tables, pads and floor.
    evidence = audit.reconstruct(m, row, z)
    legs = []
    start = at(row["legs"][0]["start_s"])
    for leg in row["legs"]:
        legs.append(leg_check(m, row, z, evidence, leg, start))
        start = at(leg["end_s"])
    for a, b in zip(legs[::2], legs[1::2]):
        require(
            a["goal"] == b["source"] == "table_B"
            and a["source"] == b["goal"] != "table_B",
            "wrong return station",
        )
    for leg in legs[1::2]:
        key = leg["label"]
        end = at(leg["end_s"])
        addr = int(m.joint(key + "_free").qposadr[0])
        center = row["legs"][leg["index"]]["destination"]
        # Each object must remain still until its next scheduled pickup.
        next_pick = next(
            (q for q in row["legs"][leg["index"] + 1 :] if q["label"] == key), None
        )
        if next_pick:
            close = next(
                e
                for e in row["events"]
                if e["state"] == "CLOSE_GRIPPER"
                and next_pick["start_s"] <= e["start"] < next_pick["end_s"]
            )
            stop = at(close["start"])
        else:
            stop = len(z["time"])
        require(stop > end, "post-delivery window")
        residual = norm(z["qpos"][end:stop, addr : addr + 3] - center)
        final_load = evidence["contacts"][end:stop, evidence["channels"][key]]
        require(
            residual.max() < 0.03
            and final_load[:, :2].any(axis=1).all()
            and not final_load[:, 2:].any(),
            "returned object disturbed",
        )
        leg["max_subsequent_error_mm"] = 1000 * residual.max()
    require(start + 1 == len(z["time"]), "truncated end")
    print("Verified twenty wrist, grasp, transport and support windows", flush=True)
    repeat = replay(m, z, commands, legs) if full else None
    continuous = not any(l["release_table_gaps"] for l in legs)
    return survey.clean(
        dict(
            ok=continuous,
            memory=memory,
            order=row["order"],
            completed=row["completed"],
            loaded_crossings=sum(
                e["loaded"] and e["success"] for e in row["guarded_crossings"]
            ),
            plan=row["plan"],
            dependencies={
                p: digest(p)
                for p in ["v53/ten_verify.py", "v53/wrist_verify.py", "v41/audit.py"]
            },
            stable_release=True,
            continuous_support_50hz=continuous,
            continuous_unloading_500hz=(
                None if not repeat else not bool(repeat["release_table_gaps"])
            ),
            times=times,
            servo=servo,
            physics=dynamics,
            legs=legs,
            total_stance_path_m=sum(l["stance_path_m"] for l in legs),
            max_error_mm=max(l["placement_mm"] for l in legs),
            mean_error_mm=np.mean([l["placement_mm"] for l in legs]),
            arms=dict(Counter(l["side"] for l in legs)),
            replay=repeat,
            report=digest(target),
            trace=digest(trace),
            verifier=digest("v54/twenty_verify.py"),
        )
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main")
    args = parser.parse_args()
    result = verify(args.name)
    write(inside("outputs/reports/v54_twenty_" + args.name + "_verify.json"), result)
    print(
        "STABLE",
        result["stable_release"],
        "CONTINUOUS 50 Hz",
        result["continuous_support_50hz"],
        "CONTINUOUS 500 Hz",
        result["continuous_unloading_500hz"],
        result["times"],
        result["max_error_mm"],
    )
