"""Replay motor commands and independently score the V5.4 traffic challenge.

From the project directory, source ./runtime.env before invoking these modules.
  python -m v54.people_trials                 # execute missing trials in the locked set
  python -m v54.people_verify                 # fresh motor replay and RGB-D spot check
  python -m v54.people_verify --check         # verify archived results without simulation
  python -m v54.people_trials --pilot 12 --tag new  # independent random scenario

The task is a separate, unloaded crossing in the known local corridor. Two
exogenous gait models traverse the lane, stop, and resume at changed speeds.
The chair has a passive spring-damper rail. Contacts and R1 motion are simulated.
Traffic identity uses distinctive clothing and seat color/geometry, with two
pedestrians and one movable chair expected. The policy waits at bounded gait
endpoints for visual clearance; this does not test arbitrary mid-step braking.
Reference states are only used for scoring after each recorded run.
"""

from dataclasses import asdict
import gc
import numpy as np
import mujoco as mj
from scripts.safety import guard, inside
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from v51.survey import clean
from field.evaluation import _TRIM
from . import people, people_scene as scene
from .people_trials import spec, target


class Clearance:
    def __init__(self, m):
        self.m = m
        robot = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
        chair = m.geom_bodyid == m.body("aisle_chair").id
        mocap = m.body_mocapid[m.geom_bodyid]
        fixed = (m.geom_bodyid == 0) & (m.geom_type != mj.mjtGeom.mjGEOM_PLANE)
        fixed[m.geom("floor").id] = False
        masks = dict(
            robot=robot,
            visitors=mocap >= 0,
            seat=chair,
            fixed=fixed,
            violet=(mocap >= 0) & (mocap < 9),
            jade=mocap >= 9,
        )
        groups = {
            k: np.flatnonzero(mask & (m.geom_contype != 0)) for k, mask in masks.items()
        }
        require(all(len(g) for g in groups.values()), "empty collision group")
        self.data = {}
        self.pairs = {}
        for first, second in [
            ("robot", "visitors"),
            ("robot", "seat"),
            ("visitors", "fixed"),
            ("seat", "fixed"),
            ("visitors", "seat"),
            ("violet", "jade"),
        ]:
            a, b = groups[first], groups[second]
            pair = first + "_" + second
            self.data[pair] = dict(min_m=4.0, time=None)
            self.pairs[pair] = (a, b, m.geom_rbound[a, None] + m.geom_rbound[b])

    def observe(self, d, fixtures_only=False):
        m = self.m
        for pair, (a, b, rad) in self.pairs.items():
            if fixtures_only and pair.startswith("robot"):
                continue
            near = self.data[pair]
            delta = d.geom_xpos[a, None, :] - d.geom_xpos[b]
            gap = np.einsum("ijk,ijk->ij", delta, delta)
            for j, h in zip(*np.nonzero(gap < (rad + near["min_m"]) ** 2)):
                p, q = int(a[j]), int(b[h])
                t = mj.mj_geomDistance(m, d, p, q, near["min_m"], None)
                if t < near["min_m"]:
                    near.update(
                        min_m=t,
                        time=d.time,
                        a=m.geom(p).name or p,
                        b=m.geom(q).name or q,
                    )


def physics(c, row, z, camera=False):
    """Replay unmodified recorded torques; never force robot, chair, or parcel poses."""
    from hashlib import sha256

    task = scene.build(c)
    m, r, d = task.m, task.r, task.r.d
    if not camera:
        task.vision.camera.close()
    movement = scene.Animate(c, m, d)
    check = Clearance(m)
    require(
        m.opt.timestep == 0.002
        and m.neq == m.na == m.opt.disableflags == 0
        and np.array_equal(m.opt.gravity, [0, 0, -9.81])
        and np.all(m.actuator_ctrllimited)
        and np.all(m.jnt_limited[m.actuator_trnid[:, 0]]),
        "model dynamics",
    )
    controls = z["ctrl"]
    samples = z["qpos"]
    t = z["time"]
    require(
        len(t) == len(samples) == len(controls) // 10 + 1
        and controls.shape == (row["steps"], m.nu)
        and np.isfinite(controls).all()
        and np.isfinite(samples).all()
        and abs(row["elapsed"] - row["steps"] * 0.002) < 1.0e-8
        and np.allclose(t, np.arange(len(t)) * 0.02),
        "physical time or shape",
    )
    require(np.allclose(samples[0], d.qpos), "reset")
    obs = {round(event["t"] * 500): event for event in row["log"]["observations"]}
    exposures = 0
    raw_matches = 0
    detection_matches = 0
    if camera:
        task.vision.cycle = 0
        task.vision.label = "can"

    peak = 0.0
    for j, u in enumerate(controls, 1):
        mj.mj_step1(m, d)
        d.ctrl[:] = u
        r.observer(m, d)
        movement.update(d.time + 0.002)
        mj.mj_step2(m, d)
        if j % 10 == 0:
            mj.mj_forward(m, d)
            peak = max(peak, float(np.max(abs(samples[j // 10] - d.qpos))))
            if j % 20 == 0:
                check.observe(d)
            if camera:
                task.odom.update(d)
            if camera and j in obs:
                f = task.vision.observe(d, "head", "traffic")
                detection_matches += int(people.detect(f) == obs[j]["hits"])

                h = sha256(f.rgb.tobytes() + f.depth.tobytes()).hexdigest()
                raw_matches += int(h == obs[j]["sensor_sha256"])
                exposures += 1
    if camera:
        task.vision.camera.close()
        require(exposures == len(obs), "dropped camera exposure")
    require(
        peak < 1e-6
        and len(r.bad) == len(row["collision"])
        and int(d.warning.number.sum()) == row["warnings"],
        "torque replay divergence: " + str(peak),
    )
    error = float(np.linalg.norm(r.footcenter - [2.45, 0.0]))
    require(
        abs(row["error_m"] - error) < 1.0e-6
        and np.allclose(z["feet"][-1], r.footcenter),
        "goal mismatch",
    )
    return dict(
        peak_qpos_delta=peak,
        commands=len(controls),
        contacts=len(r.bad),
        warnings=int(d.warning.number.sum()),
        replayed_images=exposures,
        matching_images=raw_matches,
        matching_detection_sets=detection_matches,
        clearance=check.data,
    )


def observation_check(row, c, z):
    actions = row["log"]["actions"]
    obs = row["log"]["observations"]
    require(
        np.all(np.diff([event["t"] for event in obs]) > 0), "observation chronology"
    )
    times = z["time"]
    q = z["qpos"]
    seat = c.chair_y - np.sign(c.chair_y) * q[:, -1]
    errors = {k: [] for k in people.TRACKS}
    stops = {k: [] for k in people.TRACKS}
    p = dict(zip(people.PEOPLE, c.people))
    for j, event in enumerate(obs):
        t = event["t"]
        truth = {k: next(scene.pose(person, t))[0][:2] for k, person in p.items()}
        truth["seat"] = (c.chair_x, float(np.interp(t, times, seat)))
        require(
            len(bytes.fromhex(event["sensor_sha256"])) == 32 and t <= row["elapsed"],
            "frame record",
        )
        for k in people.TRACKS:
            hit = event["hits"][k]
            if hit:
                errors[k].append(
                    float(np.linalg.norm(np.subtract(hit["xy"], truth[k])))
                )
            model = people.estimate(obs[: j + 1], k, t)
            require(
                model == event["estimates"].get(k), "unreproducible motion estimate"
            )
            if model and model["stopped"] and abs(truth[k][1]) < 0.08:
                stops[k].append(t)
    waits = [action for action in actions if action["kind"] == "yield"]
    finished = [w for w in waits if "end" in w]
    for w in finished:
        for k in w["tracks"]:
            ts = w["observed"][k]
            observed = [v for v in obs if v["t"] <= ts]
            require(
                ts <= w["end"]
                and observed[-1]["t"] == ts
                and observed[-1]["hits"][k]
                and all(
                    event["estimates"].get(k, {}).get("clearing")
                    for event in observed[-2:]
                )
                and any(
                    ev["hits"][k] and abs(ev["hits"][k]["xy"][1]) < 0.49
                    for ev in observed
                ),
                "gate evidence",
            )
            if k in p:
                require(
                    w["end"] > scene.clock(p[k]) + p[k].pause,
                    "departure before actor restart",
                )
            else:
                require(
                    w["end"] > c.withdraw
                    and abs(np.interp(w["end"], times, seat)) > 0.7,
                    "seat lane blocked",
                )
    if row["success"]:
        require(
            len(finished) == 2
            and [a["kind"] for a in actions]
            == ["walk", "yield", "walk", "yield", "walk"]
            and finished[0]["tracks"] == list(people.PEOPLE)
            and finished[1]["tracks"] == ["seat"]
            and actions[-1]["goal"] == 2.45,
            "missing gate",
        )
    overlaps = []
    hold_drift = []
    for w in finished:
        mask = (times >= w["t"] - 1.0e-8) & (times <= w["end"] + 1.0e-8)
        feet = z["feet"][mask]
        hold_drift.append(float(np.max(np.linalg.norm(feet - feet[0], axis=1))))
        blocked = (
            (np.abs(seat) < 0.25)
            if w["tracks"] == ["seat"]
            else np.logical_or.reduce(
                [
                    (times >= scene.clock(person))
                    & (times <= scene.clock(person) + person.pause)
                    for person in p.values()
                ]
            )
        )
        overlaps.append(float(np.count_nonzero(mask & blocked) * 0.02))
    return dict(
        blocked_samples_s=overlaps,
        hold_drift_m=hold_drift,
        frames=len(obs),
        detections={k: len(v) for k, v in errors.items()},
        max_error_m={k: max(v, default=None) for k, v in errors.items()},
        stopped={k: len(v) for k, v in stops.items()},
        holds_s=[w["end"] - w["t"] for w in finished],
        release_s=[w["end"] for w in finished],
        seat_min_lateral_m=float(np.min(np.abs(seat))),
    )


def verify(*, archived=False, resume=False):
    plan = read_json(target("_plan"))
    source = read_json(target(""))
    signature = digest(target(""))
    require(
        source["complete"]
        and len(source["rows"]) == 20
        and spec(540127, 20) == plan
        and source["plan_sha256"] == digest(target("_plan")),
        "changed plan or missing trial",
    )
    rows = []
    cache = target("_replay")
    if (archived or resume) and cache.exists():
        previous = read_json(cache)
        if previous["source"] == signature and previous["script"] == digest(__file__):
            rows = previous["rows"]
    if archived:
        require(
            len(rows) == len(source["rows"])
            and digest(cache) == read_json(target("_verify"))["replay"],
            "replay archive mismatch",
        )
    for i, row in enumerate(source["rows"]):
        c = scene.configuration(i, 540127)
        require(
            row["config"] == clean(asdict(c))
            and row["trace"] == "outputs/traces/v54_people_" + str(i) + ".npz"
            and digest(row["trace"]) == row["sha256"],
            "trace/config mismatch",
        )
        passed = (
            not row["reason"]
            and not row["collision"]
            and not row["fall"]
            and row["stable"]
            and not row["warnings"]
            and row["error_m"] < 0.05
        )
        require(row["success"] == passed, "score mismatch")
        with np.load(inside(row["trace"]), allow_pickle=False) as z:
            visual = observation_check(row, c, z)
            if i < len(rows):
                stored = rows[i]
                props = stored["physics"]
                require(
                    stored["trial"] == i
                    and stored["success"] == passed
                    and stored["vision"] == visual
                    and props["commands"] == row["steps"]
                    and props["peak_qpos_delta"] < 1.0e-6
                    and props["contacts"] == len(row["collision"])
                    and props["warnings"] == row["warnings"],
                    "stale audit",
                )
                continue
            replay = physics(c, row, z, camera=i == 0)
        rows.append(dict(trial=i, success=passed, vision=visual, physics=replay))
        write(cache, clean(dict(source=signature, script=digest(__file__), rows=rows)))
        print(
            i,
            passed,
            visual["stopped"],
            replay["peak_qpos_delta"],
            replay["matching_images"],
            {k: round(v["min_m"], 4) for k, v in replay["clearance"].items()},
            flush=True,
        )
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)
    views = [r["vision"] for r in rows]
    replay = [r["physics"] for r in rows]
    total = sum(r["success"] for r in rows)
    require(total == source["successes"] and len(rows) == 20, "aggregate mismatch")
    successful = [v for v, r in zip(views, rows) if r["success"]]
    result = dict(
        source=signature,
        script=digest(__file__),
        replay=digest(cache),
        trials=len(rows),
        passed=total,
        failed=[r["trial"] for r in rows if not r["success"]],
        layouts=len(set(r["config"]["seed"] for r in source["rows"])),
        physics_hz=500,
        clearance_hz=25,
        frames=sum(v["frames"] for v in views),
        fall=sum(r["fall"] for r in source["rows"]),
        collision=sum(bool(r["collision"]) for r in source["rows"]),
        warnings=sum(r["warnings"] for r in source["rows"]),
        replay_steps=sum(q["commands"] for q in replay),
        maximum_replay_difference=max(q["peak_qpos_delta"] for q in replay),
        trial_0_rgbd_hash_matches=[
            replay[0]["matching_images"],
            replay[0]["replayed_images"],
        ],
        trial_0_rgbd_detection_matches=replay[0]["matching_detection_sets"],
        maximum_goal_error_m=max(
            (r["error_m"] for r in source["rows"] if r["success"]), default=None
        ),
        min_gap_m={
            k: min(q["clearance"][k]["min_m"] for q in replay)
            for k in replay[0]["clearance"]
        },
        stopped_trials={
            k: sum(v["stopped"][k] > 0 for v in views) for k in people.TRACKS
        },
        detected_frames={
            k: sum(v["detections"][k] for v in views) for k in people.TRACKS
        },
        max_error_m={
            k: max(
                (v["max_error_m"][k] for v in views if v["detections"][k]), default=None
            )
            for k in people.TRACKS
        },
        held_during_obstruction=[
            sum(v["blocked_samples_s"][i] > 0 for v in successful) for i in range(2)
        ],
        max_hold_drift_m=max(
            (max(v["hold_drift_m"]) for v in successful), default=None
        ),
        approach_left=sum(c["people"][0]["direction"] > 0 for c in plan["cases"]),
        chair_left=sum(c["chair_y"] > 0 for c in plan["cases"]),
        completed_hold_ranges_s=(
            [
                [
                    min(v["holds_s"][i] for v in successful),
                    max(v["holds_s"][i] for v in successful),
                ]
                for i in range(2)
            ]
            if successful
            else []
        ),
        notes="Unloaded independent challenge. Contact checks at 500 Hz, geometric surface gaps sampled separately at 25 Hz. Replayed all actuator commands. First trial only for head-pixel hash rerender. Color and shape priors; post-hoc scene truth for detection error. Stopped flags count RGB-D velocity <=55 mm/s while reference lateral offset <80 mm.",
    )
    if archived:
        require(clean(result) == read_json(target("_verify")), "incorrect aggregate")
    else:
        write(target("_verify"), clean(result))
    return result


def check():
    return verify(archived=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    import cv2

    guard()
    p = ArgumentParser(description=__doc__)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    print(verify(archived=args.check, resume=args.resume), flush=True)
