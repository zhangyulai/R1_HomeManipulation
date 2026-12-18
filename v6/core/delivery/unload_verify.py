"""Original twenty-transfer audit plus consistency checks on the new actuator logs."""

from argparse import ArgumentParser
from dataclasses import asdict
from unittest.mock import patch
import numpy as np

from controllers.gripper import CFG
from scripts.check_media import read_json, digest, require
from scripts.safety import inside
from tasks.tabletop_cli import write
from v51 import world
from v53.ten import ORDER
from . import twenty_verify
from .unload import paths, PROFILE, signature
from .unload_control import DT, STEPS


def profile_check(row, trace, replayed):
    """Compare all 6000 release contacts and the Apple PD law at each archived state."""
    events = [e for e in row["events"] if e["state"] == "RELEASE_CAN"]
    report = row["unload"]
    require(
        report["profile"] == asdict(PROFILE) and report["dt_s"] == DT,
        "wrong release parameters",
    )
    logs = report["windows"]
    require(
        len(logs) == len(events) == 20 and replayed["release_samples"] == 20 * STEPS,
        "incomplete monitoring",
    )
    gaps = [[] for _ in logs]
    for gap in replayed["release_table_gaps"]:
        i = gap["cycle"]
        gaps[i].append(round((gap["t"] - events[i]["start"]) / DT))
    m = world.Reset(row["apartment_start"]).model(row["seed"], ORDER)
    with np.load(trace, allow_pickle=False) as z:
        commands = z["commands"]
        q = z["qpos"]
        v = z["qvel"]
    windows = []
    n = 0
    for i, (leg, event, log) in enumerate(zip(row["legs"], events, logs)):
        start = round(event["start"] / DT)
        require(
            log["count"] == STEPS == round((event["end"] - event["start"]) / DT)
            and log["cycle"] == i
            and log["label"] == leg["label"]
            and log["smoothed"] == (leg["label"] == "apple")
            and abs(log["start"] - event["start"]) < 1e-7
            and log["missing"] == gaps[i],
            "online/replayed release log mismatch",
        )
        peak = np.max(np.abs(np.diff(commands[start - 1 : start + STEPS, 26:], axis=0)))
        require(abs(log["peak_change_n"] - peak) < 1e-10, "actuator variation")
        if not log["smoothed"]:
            continue
        slots = slice(26, 28) if leg["side"] == "left" else slice(28, 30)
        joints = m.actuator_trnid[slots, 0]
        iq, iv = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        require(start % 10 == 0, "release misaligned")
        worst = 0.0
        for k in range(0, STEPS, 10):
            force, width = PROFILE.values(k)
            j = (start + k) // 10
            spring = CFG["kp"] * (width / 2 - q[j, iq])
            ctrl = np.clip(
                np.maximum(spring, -force) - CFG["kd"] * v[j, iv], -30.0, 30.0
            )
            worst = max(worst, float(np.max(abs(ctrl - commands[start + k, slots]))))
            n += 1
        require(worst < 1e-10, "gripper PD law mismatch")
        windows.append(
            dict(
                leg=i + 1,
                side=leg["side"],
                peak_change_n=float(peak),
                max_pd_error_n=worst,
            )
        )
    require(n == 120 and len(windows) == 4, "missing apple command checks")
    return dict(
        apple_windows=windows,
        control_samples=4 * STEPS,
        pd_checks_at_50hz=n,
        all_release_samples=20 * STEPS,
        uninterrupted_500hz=sum(not x for x in gaps),
    )


def verify(name):
    # Only the input names and source list differ. Original contact, force,
    # event, stability, transport and motor replay checks remain unmodified.
    with patch.multiple(twenty_verify, paths=paths, signature=signature):
        report = twenty_verify.verify(name)
    target, trace = paths(name)
    row = read_json(target)
    report["unload"] = profile_check(row, trace, report["replay"])
    report["dependencies"]["v54/twenty_verify.py"] = report["verifier"]
    report["verifier"] = digest("v54/unload_verify.py")
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--name", default="main")
    args = p.parse_args()
    target = paths(args.name)[0]
    require(args.name != "plan", "reserved name")
    report = verify(args.name)
    out = inside(target.with_name(target.stem + "_verify.json"))
    if out.exists():
        require(read_json(out) == report, "existing verification differs")
    else:
        write(out, report)
    print(
        "Stable",
        report["stable_release"],
        "continuous 50 Hz",
        report["continuous_support_50hz"],
        "continuous 500 Hz",
        report["continuous_unloading_500hz"],
        "replay",
        report["replay"],
        "unload",
        report["unload"],
    )
