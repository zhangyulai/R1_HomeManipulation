"""Read-only integrity and contact checks for one V4.1 delivery trace.

check("five") returns JSON data. At the 50 Hz recorded states we reconstruct
kinematics, collision pairs and contact forces. The 500 Hz comparison is the
live motor-only shadow audit in the mission report. Only every tenth control
is retained in the NPZ, so this checker does not claim a new 500 Hz rollout.
"""

from hashlib import sha256
import json
import re

import mujoco as mj
import numpy as np

from autonomy.audit import _validate
from scripts.check_media import digest, read_json, require
from scripts.safety import inside
from simulation.tabletop import SPECS
from .objects import family, catalogue, model

ARRAYS = (
    "time qpos qvel ctrl phase feet table force can width carry label cycle "
    "side target stand_xy slip tilt rel tcp"
).split()
SIDES = ("left", "right")
HZ = 50


def at(t):
    i = round(HZ * t)
    require(abs(i / HZ - t) < 1e-6, f"Off-clock event at {t}")
    return i


def norm(p):
    return np.linalg.norm(p, axis=-1)


def timeline(r, z):
    t = z["time"]
    n = len(t)
    require(n == at(r["duration_s"]) + 1 and (n - 1) * 10 == r["steps"], "Clock length")
    require(np.max(abs(t - np.arange(n) / HZ)) < 1e-6, "Discontinuous clock")
    for key, a in z.items():
        require(len(a) == n, f"Missing samples in {key}")
        if a.dtype.kind in "if":
            require(np.isfinite(a).all(), f"Non-finite {key}")
    require(
        r["success"]
        and not any(r.get(k) for k in ("fall", "collision", "dropped", "warnings", "reason")),
        "Failed or unsafe mission",
    )
    require(r["completed"] == len(r["legs"]) == len(r["order"]), "Missing deliveries")
    catalogue(r["order"])
    events = r["events"]
    require(
        events[0]["state"] == "INIT"
        and events[-1]["state"] == "SUCCESS"
        and z["phase"][0] == "INIT"
        and z["phase"][-1] == "SUCCESS",
        "Missing endpoints",
    )
    last = 0
    for j, e in enumerate(events):
        a, b = at(e["start"]), at(e["end"])
        k = e["state"]
        require(a == last and a <= b < n, f"Timeline gap at {k}")
        require(
            e["ok"]
            or (
                e.get("aborted") and j + 1 < len(events) and events[j + 1]["state"] == "RETRY_GRASP"
            ),
            f"Unresolved {k}",
        )
        # A tick is stamped on completion. The final tick is marked SUCCESS.
        require(np.all(z["phase"][a + 1 : min(b + 1, n - 1)] == k), f"Trace phase differs at {k}")
        last = b
    require(
        last == n - 1 and sum(e["state"] == "INIT" for e in events) == 1, "Reset or truncated tail"
    )
    require(
        np.all(np.isin(np.diff(z["cycle"]), [0, 1]))
        and z["cycle"][0] == 0
        and z["cycle"][-1] + 1 == len(r["order"]),
        "Cycles skipped or reset",
    )
    require(np.array_equal(z["label"], np.array(r["order"])[z["cycle"]]), "Wrong payload order")
    require(
        np.array_equal(z["target"], np.array(list(map(family, r["order"])))[z["cycle"]]),
        "Payload body mismatch",
    )
    require(
        r["views"] == len(r["observations"])
        and all(0 <= at(o["t"]) < n for o in r["observations"]),
        "Observation clock",
    )
    return dict(
        fps=HZ,
        frames=n,
        events=len(events),
        duration_s=r["duration_s"],
        max_time_error_s=float(np.max(abs(t - np.arange(n) / HZ))),
    )


def dynamics(m, r, z):
    p = r["physics"]
    bodies, rails = _validate(m)
    require(p["success"] and p["steps"] == p["live_steps"] == r["steps"], "Shadow coverage")
    require(
        p["free_bodies"] == bodies
        and rails == ["sweep"]
        and p["timestep_s"] == m.opt.timestep == 0.002
        and p["gravity"] == m.opt.gravity.tolist()
        and abs(p["duration_s"] - z["time"][-1]) < 1e-6,
        "Dynamics settings",
    )
    require(not p["live_warnings"] and not p["replay_warnings"], "Simulator warnings")
    require(
        sha256(z["qpos"][0].tobytes() + z["qvel"][0].tobytes()).hexdigest()
        == p["initial_state_sha256"],
        "Incorrect initial state hash",
    )
    require(re.fullmatch("[0-9a-f]{64}", p["controls_sha256"]), "Missing motor stream hash")
    for key in ("max_qpos_error", "max_qvel_error", "max_clock_error"):
        require(0 <= p[key] < 1e-12, f"Shadow mismatch: {key}")
    for key in (
        "max_unactuated_force",
        "max_qfrc_applied",
        "max_xfrc_applied",
        "max_control_excess",
    ):
        require(p[key] == 0, f"Unexpected force or control excess: {key}")
    require(p["actuator_order"] == [m.actuator(i).name for i in range(m.nu)], "Actuator order")
    for key, width in (("qpos", m.nq), ("qvel", m.nv), ("ctrl", m.nu)):
        require(z[key].shape == (len(z["time"]), width), "Incorrect width for " + key)
    joints = m.actuator_trnid[:, 0]
    q = z["qpos"][:, m.jnt_qposadr[joints]]
    v = z["qvel"][:, m.jnt_dofadr[joints]]
    lo, hi = m.jnt_range[joints].T
    excess = np.maximum(lo - q.min(axis=0), q.max(axis=0) - hi)
    peak = np.asarray(p["max_joint_excess"])
    require(
        peak.shape == (m.nu,) and np.max(peak) < 1e-5 and np.all(excess <= peak + 1e-12),
        "Joint limit or inconsistent peak",
    )
    lo, hi = m.actuator_ctrlrange.T
    u = z["ctrl"]
    require(np.all((u >= lo) & (u <= hi)), "Out of range control")
    for measured, key in ((v, "peak_joint_speeds"), (u, "peak_torques_and_forces")):
        top = np.array(p[key])
        require(
            top.shape == (m.nu,)
            and np.isfinite(top).all()
            and np.all(np.max(abs(measured), axis=0) <= top + 1e-12),
            "Inconsistent " + key,
        )
    return dict(
        live_shadow=True,
        steps=p["steps"],
        hz=500,
        mj_version=p["mj_version"],
        initial_state_sha256=p["initial_state_sha256"],
        controls_sha256=p["controls_sha256"],
        max_qpos_error=p["max_qpos_error"],
        max_qvel_error=p["max_qvel_error"],
        max_joint_excess=float(peak.max()),
        applied_forces_zero=True,
    )


def reconstruct(m, r, z):
    """Forward dynamics only. The independently solved normal forces can differ
    slightly from those logged with the integrator's solver warm-start."""
    d = mj.MjData(m)
    n = len(z["time"])
    for group, geoms in (
        ("floor", ["floor"]),
        ("table", ["table_" + s for s in "ABC"]),
        ("pad", [s + "_pad_" + i for s in SIDES for i in ("1", "2")]),
    ):
        for key in geoms:
            m.geom(key).friction[0] = r["friction"][group]

    # Contact columns are indexed by unordered geom pair. Column 0 is forbidden.
    lut = np.zeros((m.ngeom, m.ngeom), dtype=np.int16)

    def pair(a, b, idx):
        i, j = m.geom(a).id, m.geom(b).id
        lut[i, j] = lut[j, i] = idx

    for i, s in enumerate(SIDES):
        pair(s + "_foot", "floor", i + 1)
    mates = ["table_A", "table_C", "table_B"] + [f"{s}_pad_{i}" for s in SIDES for i in (1, 2)]
    channels = {}
    for j, k in enumerate(SPECS):
        start = 3 + j * len(mates)
        channels[k] = slice(start, start + len(mates))
        for i, g in enumerate(mates):
            pair(k + "_collision", g, start + i)
    width = 3 + len(mates) * len(SPECS)
    touched = np.zeros((n, width), bool)
    load = np.zeros((n, width))
    normal = np.zeros(6)
    tcp = np.empty((n, 3))
    rel = np.empty_like(tcp)
    stand = np.empty((n, 2))
    site = [m.site(s + "_gripper_tcp").id for s in SIDES]
    soles = [m.site(s + "_sole").id for s in SIDES]
    side = np.array([SIDES.index(leg["side"]) for leg in r["legs"]])[z["cycle"]]
    tilt = np.empty(n)
    body = np.array([m.body(leg["target"]).id for leg in r["legs"]])[z["cycle"]]
    for i, t in enumerate(z["time"]):
        d.time = t
        d.qpos[:] = z["qpos"][i]
        d.qvel[:] = z["qvel"][i]
        d.ctrl[:] = z["ctrl"][i]
        d.qacc_warmstart[:] = 0
        mj.mj_forward(m, d)
        a, b = d.contact.geom.T
        ids = lut[a, b]
        if (ids == 0).any():
            j = np.argmax(ids == 0)
            raise ValueError(
                f"Unexpected contact at {t:.3f}s: {m.geom(a[j]).name}, {m.geom(b[j]).name}"
            )
        touched[i, ids] = True
        for j, code in enumerate(ids):
            if d.contact[j].efc_address >= 0:
                mj.mj_contactForce(m, d, j, normal)
                load[i, code] += max(0.0, normal[0])
        stand[i] = d.site_xpos[soles, :2].mean(axis=0)
        h = site[side[i]]
        tcp[i] = d.site_xpos[h]
        rel[i] = d.site_xmat[h].reshape(3, 3).T @ (d.xpos[body[i]] - tcp[i])
        tilt[i] = d.xmat[body[i], 8]
    require(not d.warning.number.any(), "Warnings during forward checks")
    require(np.array_equal(touched[:, 1:3], z["feet"]), "Foot contact mismatch")
    require(np.allclose(stand, z["stand_xy"], atol=1e-10, rtol=0), "Foot centre mismatch")
    require(np.all(z["qpos"][:, 2] > 0.5), "Low pelvis")
    require(np.all(1 - 2 * (z["qpos"][:, 4:6] ** 2).sum(axis=1) >= 0.65), "Pelvis tilt")
    for name in set(SPECS) - set(map(family, r["order"])):
        require(not touched[:, channels[name]][:, 2:].any(), f"Unexpected contact on {name}")
    return dict(
        contacts=touched,
        force=load,
        channels=channels,
        tcp=tcp,
        rel=rel,
        tilt=np.degrees(np.arccos(np.clip(tilt, -1, 1))),
        stand=stand,
    )


def supported(m, z, physical, leg, end):
    """Require a three-second interval including both endpoints."""
    start = end - 3 * HZ
    require(start >= 0, "Incomplete standing interval")
    window = slice(start, end + 1)
    key = leg["target"]
    j = m.joint(key + "_free")
    iq = int(j.qposadr[0])
    iv = int(j.dofadr[0])
    q = z["qpos"][window, iq : iq + 7]
    v = z["qvel"][window, iv : iv + 6]
    mask = physical["channels"][key]
    force = physical["force"][window, mask]
    contact = physical["contacts"][window, mask]
    residual = 1000 * norm(q[:, :3] - leg["destination"])
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2), -1, 1)))
    require(
        np.all(contact[:, 2])
        and np.min(force[:, 2]) > 0
        and not np.any(contact[:, [0, 1, 3, 4, 5, 6]]),
        f"{leg['label']} lacks exclusive B support",
    )
    require(
        np.max(tilt) < 10
        and np.max(residual) < 30
        and np.max(norm(v[:, :3])) < 0.005
        and np.max(norm(v[:, 3:])) < 0.08,
        f"{leg['label']} unstable on table B",
    )
    require(
        np.all(physical["force"][window, 1:3] > 0)
        and np.max(norm(z["qvel"][window, :3])) < 0.04
        and np.max(norm(z["qvel"][window, 3:6])) < 0.10,
        "Unstable final double support",
    )
    return dict(
        samples=len(q),
        seconds=3.0,
        table_B_samples=int(np.sum(contact[:, 2])),
        min_normal_N=float(force[:, 2].min()),
        min_foot_load_N=float(physical["force"][window, 1:3].min()),
        placement_mm=float(residual[-1]),
        max_placement_mm=float(residual.max()),
        max_speed_mm_s=float(norm(v[:, :3]).max() * 1000),
        max_spin_rad_s=float(norm(v[:, 3:]).max()),
        max_tilt_deg=float(tilt.max()),
    )


def inspect_leg(m, r, z, p, leg):
    i, key, label = leg["index"], leg["target"], leg["label"]
    require(label == r["order"][i] and key == family(label), "Wrong object identity")
    start, end = at(leg["start_s"]), at(leg["end_s"])
    active = np.flatnonzero(z["cycle"] == i)
    require(
        active[0] == (start + 1 if i else 0) and active[-1] == end, "Incorrect cycle boundaries"
    )
    seq = [e for e in r["events"] if e["ok"] and start <= at(e["start"]) < end]
    phases = {}
    prev = -1
    for state in (
        "NAV_SOURCE",
        "SEARCH",
        "REPOSITION",
        "PRE_GRASP",
        "OPEN_GRIPPER",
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
        index = next((j for j, e in enumerate(seq) if j > prev and e["state"] == state), None)
        require(index is not None, f"Missing or out-of-order {state}")
        phases[state] = seq[index]
        prev = index

    def bounds(state):
        e = phases[state]
        return at(e["start"]), at(e["end"])

    close, closed = bounds("CLOSE_GRIPPER")
    lift, high = bounds("LIFT_CAN")
    lower, placed = bounds("LOWER_CAN")
    opening, released = bounds("RELEASE_CAN")
    clear = bounds("RETRACT_ARM")[1]
    require(
        bounds("FINAL_STAND")[0] <= end - 150 and bounds("FINAL_STAND")[1] == end,
        "Standing interval incomplete",
    )
    require(
        phases["LIFT_CAN"]["hold_s"] >= 5
        and high - lift >= 250
        and phases["LIFT_CAN"]["lift_m"] >= 0.08,
        "Invalid lift duration or height",
    )
    require(leg["side"] in SIDES, "Missing active hand")
    hand = SIDES.index(leg["side"])
    require(np.all(z["side"][close : end + 1] == leg["side"]), "Hand changed")
    require(
        leg["survey"]["label"] == label
        and leg["survey"]["name"] == key
        and len(leg["updates"]) >= 10
        and any(
            e["cycle"] == i
            and e["target"] == label
            and e["stage"] == "before_close"
            and e["camera"] == leg["side"] + "_wrist"
            and at(e["t"]) == close
            and "xyz" in e
            for e in r["observations"]
        ),
        "Missing wrist closure evidence",
    )
    require(
        any(
            e["cycle"] == i
            and e["stage"] == "after_release"
            and released <= at(e["t"]) <= clear
            and any(o["label"] == label for o in e["objects"])
            for e in r["observations"]
        ),
        "No post-release head observation",
    )

    cols = p["channels"][key]
    contacts = p["contacts"][:, cols]
    forces = p["force"][:, cols]
    source = contacts[:, :2].any(axis=1)
    goal = contacts[:, 2]
    pads = slice(3 + 2 * hand, 5 + 2 * hand)
    other = slice(5 - 2 * hand, 7 - 2 * hand)
    bilateral = contacts[:, pads].all(axis=1)
    require(
        not contacts[:, other].any()
        and not contacts[: start + 1, pads].any()
        and not contacts[released:, pads].any(),
        "Unexpected gripper contact",
    )
    require((source | goal | bilateral)[1:].all(), "Object unsupported outside reset")
    require(
        np.array_equal(z["table"][active], np.column_stack((source, goal))[active]),
        "Recorded worktop contact differs from reconstruction",
    )
    require(
        source[close] and not goal[:lower].any() and goal[placed:].all(),
        "Invalid source/receiving contact sequence",
    )
    require((forces[placed:, 2] > 0).all(), "Lost table B load after lowering")
    require(not contacts[high - 250 : lower, :3].any(), "Worktop contact in flight")
    pinched = slice(closed, opening + 1)
    require(
        lift - closed >= 10
        and bilateral[pinched].all()
        and np.min(forces[pinched, pads]) > 1.2
        and np.min(z["force"][pinched]) > 1.2,
        "Bilateral grasp lost",
    )
    require(np.min(forces[lift - 9 : lift + 1, pads]) > 2, "Weak pre-lift pinch")
    # Verify the recorded gripper width from the two slide coordinates.
    fingers = m.actuator_trnid[26 + 2 * hand : 28 + 2 * hand, 0]
    width = z["qpos"][:, m.jnt_qposadr[fingers]].sum(axis=1)
    require(
        np.max(abs(width[close : released + 1] - z["width"][close : released + 1])) < 1e-9
        and np.min(width[pinched]) > 0.053
        and np.max(width[pinched]) < 0.079,
        "Inconsistent grip width",
    )
    require(
        opening - placed >= 5
        and width[released] > 0.08
        and np.max(z["force"][released]) < 0.01
        and np.max(z["force"][end - 150 : end + 1]) < 0.02,
        "Unsupported or incomplete release",
    )
    q = int(m.joint(key + "_free").qposadr[0])
    pos = z["qpos"][:, q : q + 3]
    require(np.array_equal(pos[active], z["can"][active]), "Active payload differs from free body")
    require(
        np.max(abs(p["tcp"][pinched] - z["tcp"][pinched])) < 1e-9
        and np.max(abs(p["rel"][pinched] - z["rel"][pinched])) < 1e-9,
        "TCP or grip frame mismatch",
    )
    require(norm(pos[clear] - p["tcp"][clear]) > 0.2, "Hand did not retract")
    carry = slice(lift + 1, opening + 1)
    require(z["carry"][carry].all(), "Missing carry markers")
    height = float(pos[high - 250 : high + 1, 2].min() - pos[close, 2])
    slip = norm(p["rel"][carry] - p["rel"][lift])
    tilt = p["tilt"][carry]
    require(
        height >= 0.08 and slip.max() <= 0.016 and tilt.max() <= 14.95,
        "Lift, slip or tilt envelope",
    )
    require(
        np.max(abs(slip - z["slip"][carry])) < 1e-9 and np.max(abs(tilt - z["tilt"][carry])) < 1e-7,
        "Slip or tilt telemetry mismatch",
    )
    path = float(norm(np.diff(p["stand"][carry], axis=0)).sum())
    require(path > 2.9 and leg["carry_m"] > 2.9, "Insufficient supported carrying distance")
    for k, value in (
        ("stance_path_m", path),
        ("max_slip_mm", 1000 * slip.max()),
        ("max_tilt_deg", tilt.max()),
    ):
        if k in leg:
            require(abs(leg[k] - value) < 1e-7, "Incorrect " + k)
    delivery = supported(m, z, p, leg, end)
    final = delivery if end == len(z["time"]) - 1 else supported(m, z, p, leg, len(z["time"]) - 1)
    drift = 1000 * norm(pos[end:] - leg["destination"])
    require(
        drift.max() < 30 and abs(delivery["placement_mm"] - leg["placement_mm"]) < 1e-6,
        "Moved after delivery or incorrect placement",
    )
    return dict(
        ok=True,
        index=i,
        label=label,
        target=key,
        side=leg["side"],
        source="A" if contacts[close, 0] else "C",
        receiver_edge=leg.get("receiver_edge"),
        close_s=close / HZ,
        lift_s=lift / HZ,
        release_s=opening / HZ,
        hold_s=5.0,
        hold_samples=251,
        min_lift_mm=1000 * height,
        carry_m=leg["carry_m"],
        stance_path_m=path,
        max_slip_mm=float(slip.max() * 1000),
        max_tilt_deg=float(tilt.max()),
        bilateral_samples=opening - closed + 1,
        minimum_pad_N=float(np.min(forces[pinched, pads])),
        verified_table_before_open_s=(opening - placed) / HZ,
        open_width_mm=float(width[released] * 1000),
        supported_through_last_frame=True,
        max_placement_since_delivery_mm=float(drift.max()),
        delivery=delivery,
        final=final,
    )


def _audit(stem):
    report = inside(f"outputs/reports/{stem}.json")
    trace = inside(f"outputs/traces/{stem}.npz")
    hashes = dict(trace_sha256=digest(trace), report_sha256=digest(report))
    r = read_json(report)
    # Let the XML compiler release temporary assets before loading telemetry.
    m = model(r["seed"], r["order"])
    with np.load(trace, allow_pickle=False) as saved:
        require(int(saved["fps"]) == HZ and int(saved["seed"]) == r["seed"], "Wrong trace")
        z = {k: saved[k] for k in ARRAYS}
    times = timeline(r, z)
    physics = dynamics(m, r, z)
    evidence = reconstruct(m, r, z)
    legs = []
    prior = 0
    for i, leg in enumerate(r["legs"]):
        require(leg["index"] == i and (not i or at(leg["start_s"]) == prior), "Discontinuous legs")
        prior = at(leg["end_s"])
        try:
            legs.append(inspect_leg(m, r, z, evidence, leg))
        except ValueError as exc:
            raise ValueError(f"Leg {i+1} ({leg['label']}): {exc}") from exc
    require(prior == len(z["time"]) - 1, "Last leg truncated")
    require(
        digest(trace) == hashes["trace_sha256"] and digest(report) == hashes["report_sha256"],
        "Inputs changed during verification",
    )
    return dict(
        ok=True,
        seed=r["seed"],
        order=r["order"],
        items=len(legs),
        clock=times,
        dynamics=physics,
        contacts_50hz=True,
        all_supported_final_3s=True,
        legs=legs,
        **hashes,
    )


def check(name):
    """Return a JSON-safe audit result. Never write an archive or advance time."""
    try:
        require(re.fullmatch("[a-z][a-z0-9_]{0,40}", name), "Invalid recording name")
        return _audit("v41_" + name)
    except (
        KeyError,
        ValueError,
        IndexError,
        TypeError,
        RuntimeError,
        OSError,
        ArithmeticError,
    ) as exc:
        return dict(ok=False, reason=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="five")
    result = check(parser.parse_args().name)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["ok"]:
        raise SystemExit(1)
