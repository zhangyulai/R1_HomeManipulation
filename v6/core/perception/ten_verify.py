"""Check one continuous ten-transfer trial from its original event and motor archives.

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
from .ten import ORDER, prep
from .ten_record import paths, signature
from .wrist_verify import review


def timeline(row, z):
    incidents = ("collision", "warnings", "reason", "fall", "dropped")
    require(
        row["success"] and row["localized"] and not any(row[k] for k in incidents),
        "unsafe trial",
    )
    order = [k for label in ORDER for k in (label, label)]
    require(
        row["order"] == order and row["completed"] == len(row["legs"]) == 10,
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
    require(
        np.array_equal(z["label"], np.array(order)[z["cycle"]])
        and np.array_equal(z["label"], z["target"]),
        "wrong object order",
    )
    require(
        z["cycle"][0] == 0
        and z["cycle"][-1] == 9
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


def replay(m, z, commands, legs):
    # Start once, supply all actuator commands, compare previous 50 Hz state archive.
    d = mj.MjData(m)
    d.qpos[:] = z["qpos"][0]
    d.qvel[:] = z["qvel"][0]
    mj.mj_forward(m, d)
    gaps = []
    # MJ step leaves contact data at the pre-integration state. Inspect this
    # data before the 50 Hz refresh, without disturbing the solver warm start.
    sample = np.repeat(z["phase"][1:] == "RELEASE_CAN", 10)
    total = 0
    for i, ctrl in enumerate(commands, 1):
        d.ctrl[:] = ctrl
        mj.mj_step(m, d)
        if sample[i - 1]:
            total += 1
            leg = legs[z["cycle"][(i - 1) // 10 + 1]]
            obj = m.geom(leg["label"] + "_collision").id
            goal = m.geom(leg["goal"]).id
            contacts = [
                int(b if a == obj else a) for a, b in d.contact.geom if obj in (a, b)
            ]
            if goal not in contacts:
                gaps.append(
                    dict(
                        t=(i - 1) * 0.002,
                        cycle=leg["index"],
                        label=leg["label"],
                        contacts=[m.geom(g).name for g in contacts],
                        center_z_mm=float(d.geom_xpos[obj, 2] * 1000),
                    )
                )
        if i % 10 == 0:
            mj.mj_forward(m, d)
            j = i // 10
            require(
                np.array_equal(z["qpos"][j], d.qpos)
                and np.array_equal(z["qvel"][j], d.qvel)
                and d.time == z["time"][j],
                f"motor replay mismatch at {i}",
            )
    require(not d.warning.number.any(), "replay warning")
    return dict(
        steps=len(commands),
        identical_states=len(z["time"]),
        warnings=0,
        release_samples=total,
        release_table_gaps=gaps,
    )


def leg_check(m, row, z, model, leg, expected_start):
    key = leg["target"]
    i = leg["index"]
    outbound = i % 2 == 0
    start, end = at(leg["start_s"]), at(leg["end_s"])
    idx = np.flatnonzero(z["cycle"] == i)
    require(
        expected_start == start
        and idx[0] == (0 if not i else start + 1)
        and idx[-1] == end,
        "leg discontinuity",
    )
    active = slice(start + 1, end + 1)
    require(
        key == row["order"][i] == leg["survey"]["label"]
        and leg["reverse"] == (not outbound),
        "reverse order",
    )
    seq = [e for e in row["events"] if e["ok"] and start <= at(e["start"]) < end]
    events = {}
    j = -1
    for phase in (
        "SEARCH",
        "REPOSITION",
        "PRE_GRASP",
        "APPROACH_CAN",
        "CLOSE_GRIPPER",
        "VERIFY_GRASP",
        "LIFT_CAN",
        "CARRY_POSE",
        "NAV_GOAL",
        "YIELD",
        "SURVEY_B",
        "ALIGN_TABLE_B",
        "PRE_PLACE",
        "LOWER_CAN",
        "VERIFY_TABLE_CONTACT",
        "RELEASE_CAN",
        "RETRACT_ARM",
        "FINAL_STAND",
    ):
        j = next(k for k, e in enumerate(seq) if k > j and e["state"] == phase)
        events[phase] = seq[j]

    def segment(phase):
        e = events[phase]
        return at(e["start"]), at(e["end"])

    close, pinch = segment("CLOSE_GRIPPER")
    lift, high = segment("LIFT_CAN")
    lower, desk = segment("LOWER_CAN")
    release, opened = segment("RELEASE_CAN")
    stand, finish = segment("FINAL_STAND")
    require(finish == end and end - stand >= 150, "stand window")
    s = m.joint(key + "_free")
    x = int(s.qposadr[0])
    v = int(s.dofadr[0])
    traj = z["qpos"][:, x : x + 3]
    require(np.array_equal(traj[active], z["can"][active]), "wrong free body")
    cols = model["channels"][key]
    h = audit.SIDES.index(leg["side"])
    pads = slice(3 + 2 * h, 5 + 2 * h)
    other = slice(5 - 2 * h, 7 - 2 * h)
    touched = model["contacts"][:, cols]
    normal = model["force"][:, cols]
    kitchen = touched[:, :2].any(axis=1)
    lounge = touched[:, 2]
    src, dst = (kitchen, lounge) if outbound else (lounge, kitchen)
    require(
        np.array_equal(z["table"][active], np.c_[src, dst][active]),
        "table contact classification",
    )
    require(
        src[close]
        and not dst[start + 1 : lower].any()
        and dst[desk : release + 1].all()
        and dst[opened : end + 1].all(),
        "wrong pickup/delivery surface",
    )
    require(
        not touched[active, other].any() and not touched[opened : end + 1, pads].any(),
        "unexpected finger contact",
    )
    support = src | dst | touched[:, pads].all(axis=1)
    require(
        support[start + 1 : release + 1].all() and support[opened : end + 1].all(),
        "support gap",
    )
    # Preserve all transient differences during finger unloading. Keep the
    # strict continuous support test separate from the final 3 s stability.
    gaps = [
        dict(
            t=j / 50,
            contacts=int(touched[j, pads].sum()),
            z_mm=float(1000 * traj[j, 2]),
        )
        for j in range(release, opened)
        if not dst[j]
    ]
    secured = slice(pinch, release + 1)
    require(
        np.min(normal[secured, pads]) > 1.2 and np.min(z["force"][secured]) > 1.2,
        "bilateral contact lost",
    )
    require(
        (z["side"][secured] == leg["side"]).all()
        and z["carry"][lift + 1 : release + 1].all(),
        "carry gap",
    )
    require(not touched[high - 250 : lower, :3].any(), "on table during transport")
    height = traj[high - 250 : high + 1, 2].min() - traj[close, 2]
    require(
        high - lift >= 250 and height >= 0.08 and events["LIFT_CAN"]["hold_s"] >= 5,
        "unverified lift",
    )
    require(
        release - desk >= 5
        and z["width"][opened] > 0.08
        and z["force"][opened].max() < 0.01,
        "incomplete release",
    )
    carry = slice(lift + 1, release + 1)
    slip = norm(model["rel"][carry] - model["rel"][lift])
    tilt = model["tilt"][carry]
    length = norm(np.diff(model["stand"][carry], axis=0)).sum()
    require(
        slip.max() <= 0.016
        and tilt.max() <= 14.95
        and length > 2.9
        and leg["carry_m"] > 2.9,
        "transport outside envelope",
    )
    final = slice(end - 150, end + 1)
    error = 1000 * norm(traj[final] - leg["destination"])
    require(
        np.max(error) < 30 and abs(error[-1] - leg["placement_mm"]) < 1e-7,
        "reported placement error",
    )
    require(
        normal[final, :3].sum(axis=1).min() > 0 and normal[final, 3:].max() == 0,
        "final support",
    )
    require(
        (model["force"][final, 1:3] > 0).all() and model["tilt"][final].max() < 10,
        "stand or tilt",
    )
    require(
        norm(z["qvel"][final, v : v + 3]).max() < 0.005
        and norm(z["qvel"][final, v + 3 : v + 6]).max() < 0.08,
        "moving payload",
    )
    require(
        norm(z["qvel"][final, :3]).max() < 0.04
        and norm(z["qvel"][final, 3:6]).max() < 0.1,
        "moving pelvis",
    )
    observations = [o for o in row["observations"] if o["cycle"] == i]
    require(
        any(
            o["stage"] == "after_release"
            and opened <= at(o["t"]) <= stand
            and any(hit["label"] == key for hit in o["objects"])
            for o in observations
        ),
        "missing release view",
    )
    require(
        any(
            o["stage"] == "before_close"
            and at(o["t"]) == close
            and o["camera"] == leg["side"] + "_wrist"
            for o in observations
        ),
        "missing close view",
    )
    cross = [
        c
        for c in row["guarded_crossings"]
        if c["loaded"] and lift <= at(c["start"]) < at(c["end"]) <= lower
    ]
    require(
        len(cross) == 1
        and cross[0]["success"]
        and cross[0]["predicted_clearance"] >= 0.695,
        "unsafe crossing",
    )
    region = ["table_A", "table_C", "table_B"]
    return dict(
        index=i,
        label=key,
        side=leg["side"],
        release_table_gaps=gaps,
        source=region[int(np.argmax(touched[close, :3]))],
        goal=region[int(np.argmax(touched[end, :3]))],
        lift_m=height,
        placement_mm=error[-1],
        stance_path_m=length,
        peak_slip_mm=1000 * slip.max(),
        peak_tilt_deg=tilt.max(),
        hold_min_N=normal[secured, pads].min(),
        standing_samples=151,
        loaded_crossing=cross[0],
        start_s=start / 50,
        end_s=end / 50,
    )


def verify(name="main", full=True):
    guard()
    target, trace = paths(name)
    row = read_json(target)
    expected_source = signature()
    if "v53/ten_gentle.py" in row["source"]:
        expected_source["v53/ten_gentle.py"] = digest("v53/ten_gentle.py")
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
        residual = norm(z["qpos"][end:, addr : addr + 3] - center)
        final_load = evidence["contacts"][end:, evidence["channels"][key]]
        require(
            residual.max() < 0.03
            and final_load[:, :2].any(axis=1).all()
            and not final_load[:, 2:].any(),
            "returned object disturbed",
        )
        leg["max_subsequent_error_mm"] = 1000 * residual.max()
    require(start + 1 == len(z["time"]), "truncated end")
    print("Verified ten wrist, grasp, transport and support windows", flush=True)
    repeat = replay(m, z, commands, legs) if full else None
    continuous = not any(l["release_table_gaps"] for l in legs)
    return survey.clean(
        dict(
            ok=continuous,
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
            verifier=digest("v53/ten_verify.py"),
        )
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main")
    args = parser.parse_args()
    result = verify(args.name)
    write(inside("outputs/reports/v53_ten_" + args.name + "_verify.json"), result)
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
