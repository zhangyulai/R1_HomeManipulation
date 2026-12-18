"""Replayable MuJoCo corridor runs with two walkers and one rolling chair."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import gc
import cv2
import numpy as np
import mujoco as mj
from scripts.safety import guard, inside
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from v51.survey import clean
from field.evaluation import _TRIM
from . import people, people_scene as scene


def target(tag):
    return inside("outputs/reports/v54_people" + tag + ".json")


def run(c, label, verbose=False):
    task = scene.build(c)
    r, m, d = task.r, task.m, task.r.d
    animate = scene.Animate(c, m, d)
    original = r.observer
    commands = []
    signals = []

    def watch(m, d):
        original(m, d)
        commands.append(d.ctrl.copy())
        if r.steps % 10 == 0:
            signals.append([float(d.time), float(d.qpos[animate.chair])])
        # Current contacts and motor commands were evaluated by mj_step1.
        # Roll the exogenous poses forward for the next physics time.
        animate.update(d.time + m.opt.timestep)

    r.observer = watch

    def capture(f, observation):
        observation["sensor_sha256"] = sha256(
            f.rgb.tobytes() + f.depth.tobytes()
        ).hexdigest()
        if verbose:
            print(
                round(observation["t"], 2),
                observation["phase"],
                {
                    k: [round(a, 3) for a in q["xy"]]
                    for k, q in observation["hits"].items()
                    if q
                },
                {
                    k: [round(q["vy"], 2), q["clearing"]]
                    for k, q in observation["estimates"].items()
                },
                flush=True,
            )

    fault = None
    try:
        people.navigate(task, capture)
    except (ValueError, RuntimeError) as exc:
        fault = str(exc)
    finally:
        task.vision.camera.close()
    log = getattr(task, "people_log", dict(observations=[], actions=[], goal=2.45))
    distance = float(np.linalg.norm(r.footcenter - [log["goal"], 0]))
    ok = bool(
        not fault
        and not r.bad
        and not task.s.fell
        and task.s.stable()
        and not d.warning.number.sum()
        and distance < 0.05
    )
    path = "outputs/traces/v54_people_" + label + ".npz"
    z = r.data()
    np.savez_compressed(
        inside(path),
        time=z["time"],
        qpos=z["qpos"],
        feet=z["stand_xy"],
        ctrl=np.asarray(commands),
        chair=np.asarray(signals),
    )
    row = dict(
        config=asdict(c),
        success=ok,
        reason=fault,
        collision=r.bad,
        fall=task.s.fell,
        stable=task.s.stable(),
        error_m=distance,
        steps=r.steps,
        elapsed=float(d.time),
        warnings=int(d.warning.number.sum()),
        log=log,
        trace=path,
        sha256=digest(path),
    )
    print(
        "RESULT",
        label,
        ok,
        fault,
        round(d.time, 2),
        distance,
        r.bad,
        log["actions"],
        flush=True,
    )
    return clean(row)


def spec(key, count):
    return clean(
        dict(
            key=key,
            cases=[asdict(scene.configuration(i, key)) for i in range(count)],
            source={
                p: digest(p)
                for p in (
                    "v54/people.py",
                    "v54/people_scene.py",
                    "v54/people_trials.py",
                    "v52/test_traffic.py",
                    "v53/traffic.py",
                    "v53/obstacle.py",
                    "v51/core.py",
                    "v51/rooms.py",
                    "whole_table/motion.py",
                    "field/rig.py",
                    "field/perception.py",
                    "simulation/environment.py",
                    "whole_table/world.py",
                    "v5/navigation.py",
                    "v51/world.py",
                )
            },
            description="Unloaded crossing of a local 2.45 m corridor with two prescribed articulated visitors and an independently simulated passive chair on a spring-damper rail. Challenge-specific clothing and geometry; route decisions see only RGB-D observations and odometry. 500 Hz simulation, head exposures during and between gait segments.",
        )
    )


def main():
    p = ArgumentParser()
    p.add_argument("--pilot", type=int)
    p.add_argument("--tag", default="pilot")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    guard()
    cv2.setNumThreads(1)
    if a.pilot is not None:
        require(a.tag.isalnum(), "bad tag")
        label = a.tag + "_" + str(a.pilot)
        require(not target("_" + label).exists(), "provide a fresh pilot label")
        write(
            target("_" + label),
            run(scene.configuration(a.pilot, 54690), label, a.verbose),
        )
        return
    key = 540127
    plan = spec(key, 20)
    if not target("_plan").exists():
        write(target("_plan"), plan)
    require(plan == read_json(target("_plan")), "changed source or fixtures")
    signature = digest(target("_plan"))
    out = target("")
    rows = []
    if out.exists():
        data = read_json(out)
        require(signature == data["plan_sha256"], "different campaign")
        rows = data["rows"]
        for i, r in enumerate(rows):
            require(
                plan["cases"][i] == r["config"] and digest(r["trace"]) == r["sha256"],
                "stale evidence",
            )
    for i in range(len(rows), len(plan["cases"])):
        rows.append(run(scene.configuration(i, key), str(i), a.verbose))
        require(plan == spec(key, 20), "changed source")
        write(
            out,
            dict(
                plan_sha256=signature,
                rows=rows,
                complete=len(rows) == len(plan["cases"]),
                successes=sum(q["success"] for q in rows),
            ),
        )
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)


if __name__ == "__main__":
    main()
