"""Finger approach diagnostic with archived body feedback, before a fresh run.

These are short, approximate local trials. The standing reference and the
warm-start solver state are absent in the archive. Only a new end-to-end
simulation and an independent motor replay can establish mission success.
"""

from argparse import ArgumentParser
import json
import mujoco as mj
import numpy as np

from controllers.gripper import Grippers
from controllers.whole_body import WholeBody
from scripts.check_media import digest, require, read_json
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from v51 import world
from v53.ten import ORDER
from .pinch import pinch, reference
from controllers.gripper import CFG
from controllers.locomotion import blend
from v51.survey import clean


def touched_only(g, side, label, k, margin, cap):
    # First diagnostic. Capping only after a touch did not reliably keep
    # both fingers on the object. The second variant caps before impact.
    target = reference(k, label, margin)
    ch = g.channels[side]
    q = g.d.qpos[g.iq[ch]]
    touch = np.isin(g.pad[side], g.d.contact.geom)
    limit = cap + (CFG["force"] - cap) * blend((k - 209) / 80)
    g.target[ch] = np.where(touch, np.maximum(target, q - limit / CFG["kp"]), target)


def trial(m, case, soft):
    d = mj.MjData(m)
    d.time = case["t"]
    d.qpos[:] = case["q"]
    d.qvel[:] = case["v"]
    mj.mj_forward(m, d)
    body = WholeBody(m)
    g = Grippers(m, d)
    g.can = m.geom(case["label"] + "_collision").id
    src = m.geom(case["source"]).id
    side = case["side"]
    pads = set(g.pad[side])
    slots = slice(26, 28) if side == "left" else slice(28, 30)
    zeros = np.zeros(36)
    gaps = []
    table_gaps = []
    speed = []
    forces = []
    for k, cmd in enumerate(case["commands"]):
        mj.mj_step1(m, d)
        others = {
            int(a if b == g.can else b) for a, b in d.contact.geom if g.can in (a, b)
        }
        if src not in others:
            table_gaps.append(k)
            if not pads.issubset(others):
                gaps.append(k)
        if others & pads and not speed:
            speed = list(abs(d.qvel[g.iv[g.channels[side]]]) * 1000)
        ref = case["reference"][k][0] if soft else d.qpos.copy()
        body.torque(d, ref, zeros, zeros, 0.5)
        if not soft:
            case["reference"].append((ref, d.ctrl[:26].copy()))
            d.ctrl[:] = cmd
        else:
            dt = d.ctrl[:26] - case["reference"][k][1]
            d.ctrl[:] = cmd
            d.ctrl[:26] = np.clip(cmd[:26] + dt, -body.limit, body.limit)
            controller, args = soft
            controller(g, side, case["label"], k, *args)
            g.drive()
            other = slice(28, 30) if side == "left" else slice(26, 28)
            d.ctrl[other] = cmd[other]
        forces.append(d.ctrl[slots].copy())
        mj.mj_step2(m, d)
        if (k + 1) % 10 == 0:
            mj.mj_forward(m, d)
    require(not d.warning.number.any(), "MuJoCo warning")
    return dict(
        missing=gaps,
        table_gaps=table_gaps,
        final_pad_n=g.get_gripper_contact(side).tolist(),
        pad_speed_mm_s=speed,
        peak_delta_n=float(np.abs(np.diff(forces, axis=0)).max()),
    )


def evaluate(index):
    """Replay only the original 0.6 s gripper windows selected for V6 development."""
    path = f"assets/v6/pinch_{index}.npz"
    require(digest(path) == read_json("v6/manifest.json")["files"][path], "input changed")
    with np.load(inside(path), allow_pickle=False) as windows:
        r = json.loads(windows["meta"].item())
        cases = r["cases"]
        positions, velocities, commands = (windows[k] for k in ("qpos", "qvel", "commands"))
        require(len(cases) == 20 and commands.shape[:2] == (20, 300), "pinch windows")
        for i, case in enumerate(cases):
            case.update(q=positions[i], v=velocities[i], commands=commands[i])
    m = world.Reset(r["apartment_start"]).model(r["seed"], ORDER)
    for group, keys in (
        ("floor", ["floor"]),
        ("table", ["table_" + k for k in "ABC"]),
        ("pad", [s + "_pad_" + k for s in ("left", "right") for k in ("1", "2")]),
    ):
        for key in keys:
            m.geom(key).friction[0] = r["friction"][group]
    for case in cases:
        case["baseline"] = trial(m, case, None)
    return m, cases


def scan(samples, p, controller):
    results = []
    for m, cases in samples:
        for c in cases:
            soft = trial(m, c, (controller, p))
            results.append(
                dict(leg=c["leg"], label=c["label"], baseline=c["baseline"], soft=soft)
            )
    print(
        p,
        "gaps",
        sum(len(r["soft"]["missing"]) for r in results),
        "weakest",
        min(min(r["soft"]["final_pad_n"]) for r in results),
        "case/gaps",
        [
            (r["label"], r["leg"], r["soft"]["missing"][:4])
            for r in results
            if r["soft"]["missing"]
        ],
        flush=True,
    )
    return results


if __name__ == "__main__":
    guard()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("dev", "dev2", "both"), default="both")
    requested = parser.parse_args().variant
    samples = [evaluate(1), evaluate(2)]
    for key, control, params in (
        (
            "dev",
            touched_only,
            [
                (0.002, 0.07),
                (0.001, 0.06),
                (0.001, 0.02),
                (0.0015, 0.02),
                (0.0008, 0.02),
            ],
        ),
        (
            "dev2",
            pinch,
            [
                (0.0008, 0.11),
                (0.001, 0.15),
                (0.001, 0.10),
                (0.001, 0.08),
                (0.0012, 0.15),
                (0.001, 0.20),
                (0.002, 0.15),
            ],
        ),
    ):
        if requested not in (key, "both"):
            continue
        results = [dict(args=p, results=scan(samples, p, control)) for p in params]
        dest = inside("outputs/reports/v6_pinch_" + key + ".json")
        data = clean(
            dict(scope="Forty isolated archival pinch windows", trials=results)
        )
        if not dest.exists():
            write(dest, data)
        require(read_json(dest) == data, "archival diagnostic changed")
