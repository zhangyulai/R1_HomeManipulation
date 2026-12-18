"""Independent MuJoCo motor replay for the interleaved request schedule.

This keeps all physical checks from v54.unload_diagnose. Source and target
roles follow the frozen stack plan rather than the parity of each leg.
A 2 ms anomaly counts as failure even if it never appeared at 50 Hz.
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
from .relay_plan import locked, paths
from .relay import signature
from v54.unload_verify import profile_check
from v54 import twenty_verify
from unittest.mock import patch
from .pinch import pinch
from controllers.gripper import CFG, Grippers
from v53.wrist_verify import review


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
    closing = np.repeat(z["phase"][1:] == "CLOSE_GRIPPER", 10)
    close_gaps = []
    all_gaps = []
    # As in V5, reset releases the free objects 50 micrometres above
    # the table. Report settle samples before the first requested leg.
    activation = round(legs[0]["start_s"] * 500)
    startup_gaps = []
    max_error = 0.0
    g = Grippers(m, d)
    k = 0
    maps = []
    for leg in legs:
        obj = m.geom(leg["label"] + "_collision").id
        pads = {m.geom(leg["side"] + "_pad_" + str(t)).id for t in (1, 2)}
        src = m.geom(leg["source"]).id
        dst = m.geom(leg["goal"]).id
        maps.append((obj, pads, src, dst))
    arm = 0
    counts = []
    for t in range(len(legs)):
        counts.append(dict(samples=0, unsupported=0))

    total = 0
    for i, ctrl in enumerate(commands, 1):
        t = i - 1
        arm = z["cycle"][t // 10 + 1]
        obj, pads, src, dst = maps[arm]
        if closing[t]:
            current = legs[arm]
            side = current["side"]
            pinch(g, side, current["label"], k)
            ch = g.channels[side]
            q, v = d.qpos[g.iq[ch]], d.qvel[g.iv[ch]]
            pd = np.clip(
                np.maximum(CFG["kp"] * (g.target[ch] - q), -CFG["force"])
                - CFG["kd"] * v,
                -30.0,
                30.0,
            )
            max_error = max(max_error, float(abs(pd - ctrl[26:][ch]).max()))
            k += 1
        elif k:
            require(k == 300, "incorrect pinch length")
            k = 0
        d.ctrl[:] = ctrl
        mj.mj_step(m, d)
        contacts = d.contact.geom
        seen = {int(b if a == obj else a) for a, b in contacts if obj in (a, b)}
        if t < activation:
            if src not in seen:
                startup_gaps.append(t)
        else:
            counts[arm]["samples"] += 1
        if (
            t >= activation
            and src not in seen
            and dst not in seen
            and not pads.issubset(seen)
        ):
            counts[arm]["unsupported"] += 1
            all_gaps.append(
                dict(
                    step=t,
                    leg=int(arm) + 1,
                    label=legs[arm]["label"],
                    phase=str(z["phase"][t // 10 + 1]),
                    contacts=[m.geom(gid).name for gid in seen],
                )
            )
        if closing[i - 1]:
            leg = legs[z["cycle"][(i - 1) // 10 + 1]]
            obj = m.geom(leg["label"] + "_collision").id
            src = m.geom(leg["source"]).id
            pads = [m.geom(leg["side"] + "_pad_" + str(k)).id for k in (1, 2)]
            others = {
                int(b if a == obj else a) for a, b in d.contact.geom if obj in (a, b)
            }
            if src not in others and not set(pads).issubset(others):
                gap = dict(
                    leg=leg["index"] + 1,
                    label=leg["label"],
                    t=(i - 1) * 0.002,
                    step=i - 1,
                    contacts=[m.geom(g).name for g in sorted(others)],
                    center_z_mm=float(d.geom_xpos[obj, 2] * 1000),
                )
                if leg["label"] == "box":
                    top = d.geom_xpos[src, 2] + m.geom_size[src, 2]
                    lower = d.geom_xpos[obj, 2] - np.dot(
                        abs(d.geom_xmat[obj, 6:9]), m.geom_size[obj]
                    )
                    gap["lowest_corner_um_above_table"] = float((lower - top) * 1e6)
                close_gaps.append(gap)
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
        close_samples=int(closing.sum()),
        close_support_gaps=close_gaps,
        close_error_n=max_error,
        all_steps=counts,
        startup_samples=activation,
        startup_settling_steps=startup_gaps,
        all_support_gaps=all_gaps,
    )


def leg_check(m, row, z, model, leg, expected_start, failures):
    key = leg["target"]
    i = leg["index"]
    outbound = not locked()["reverse"][i]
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
    bad = [
        j
        for j in range(start + 1, end + 1)
        if (j <= release or j >= opened) and not support[j]
    ]
    for j in bad:
        failures.append(
            dict(
                leg=i + 1,
                reason="support gap",
                label=key,
                phase=str(z["phase"][j]),
                t=j / 50,
                side=leg["side"],
                pad_contact=touched[j, pads].tolist(),
                pad_force_n=normal[j, pads].tolist(),
                table_contacts=touched[j, :3].tolist(),
                center_z_mm=1000 * float(traj[j, 2]),
            )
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
        and length >= 3.0
        and leg["carry_m"] >= 3.0,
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


def diagnose(name="main"):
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
    with patch.object(twenty_verify, "locked", locked):
        times = twenty_verify.timeline(row, z)
    servo = review(row)
    dynamics = audit.dynamics(m, row, z)
    # reconstruct reinstates the logged friction for all three tables, pads and floor.
    evidence = audit.reconstruct(m, row, z)
    failures = []
    legs = []
    start = at(row["legs"][0]["start_s"])
    for leg in row["legs"]:
        start_count = len(failures)
        metrics = leg_check(m, row, z, evidence, leg, start, failures)
        metrics["strict_leg_check"] = len(failures) == start_count
        legs.append(metrics)
        start = at(leg["end_s"])
    pending = {}
    for leg in legs:
        key = leg["label"]
        if key in pending:
            orig = pending.pop(key)
            require(
                orig["source"] == leg["goal"] != "table_B"
                and orig["goal"] == leg["source"] == "table_B",
                "wrong return station",
            )
        else:
            require(
                leg["goal"] == "table_B" and leg["source"] != "table_B",
                "wrong outbound",
            )
            pending[key] = leg
    require(not pending, "not all items returned")
    for leg in legs:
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
            and final_load[
                :, ["table_A", "table_C", "table_B"].index(leg["goal"])
            ].all()
            and not final_load[:, 3:].any(),
            "returned object disturbed",
        )
        leg["max_subsequent_error_mm"] = 1000 * residual.max()
    require(start + 1 == len(z["time"]), "truncated end")
    print("Strict failures", failures, flush=True)
    repeat = replay(m, z, commands, legs)
    print(
        "Replay",
        repeat["steps"],
        "errors",
        len(repeat["all_support_gaps"]),
        len(repeat["release_table_gaps"]),
        flush=True,
    )
    require(
        repeat["close_samples"] == 6000 == repeat["release_samples"]
        and repeat["close_error_n"] < 1e-10,
        "500 Hz grip reference",
    )
    require(len(row["closure"]) == 20, "missing closure")
    for i, log in enumerate(row["closure"]):
        ids = [
            gap["step"] - round(log["start"] * 500)
            for gap in repeat["close_support_gaps"]
            if gap["leg"] == i + 1
        ]
        require(
            log["missing"] == ids and log["cycle"] == i and log["count"] == 300,
            "online pinch mismatch",
        )
    del commands, z, evidence, m
    control = profile_check(row, trace, repeat)
    continuous = not any(l["release_table_gaps"] for l in legs)
    return survey.clean(
        dict(
            ok=continuous
            and not failures
            and not repeat["all_support_gaps"]
            and not repeat["close_support_gaps"]
            and not repeat["release_table_gaps"],
            continuous_support_500hz=not repeat["all_support_gaps"]
            and not repeat["release_table_gaps"]
            and not repeat["close_support_gaps"],
            strict_failures=failures,
            unload=control,
            continuous_unloading_50hz=continuous,
            memory=memory,
            order=row["order"],
            completed=row["completed"],
            loaded_crossings=sum(
                e["loaded"] and e["success"] for e in row["guarded_crossings"]
            ),
            plan=row["plan"],
            dependencies={
                p: digest(p)
                for p in [
                    "v53/ten_verify.py",
                    "v53/wrist_verify.py",
                    "v41/audit.py",
                    "v54/twenty_verify.py",
                    "v54/unload_verify.py",
                ]
            },
            stable_release=True,
            continuous_support_50hz=continuous and not failures,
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
            verifier=digest("v6/relay_verify.py"),
        )
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main")
    name = parser.parse_args().name
    require(name != "plan", "reserved trial name")
    target = paths(name)[0]
    report = diagnose(name)
    result = inside(target.with_name(target.stem + "_verify.json"))
    if result.exists():
        require(read_json(result) == report, "existing diagnostic differs")
    else:
        write(result, report)
    print(
        "Strict pass",
        report["ok"],
        "stable release",
        report["stable_release"],
        "unloading 500Hz",
        report["continuous_unloading_500hz"],
    )
    require(report["ok"], "strict checks not passed")
