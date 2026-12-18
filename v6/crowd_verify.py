"""Offline verification and independent motor replay of the loaded crossing.

Run python -m v6.crowd_campaign, then python -m v6.crowd_blocked and finally
python -m v6.crowd_verify. Use --check for a static recheck of all records.
Pilot drives, the 20 randomized conditions, and the blocked negative control
are kept separately. The latter must fail delivery with the can still held.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import gc

import cv2
import numpy as np

from field.evaluation import _TRIM
from scripts.safety import guard
from scripts.check_media import require, read_json, digest
from tasks.tabletop_cli import write
from v51.survey import clean
from v53.wrist_verify import review as wrist_review
from v54 import people
from . import crowd_campaign as campaign
from .crowd_trials import scene, target, trace
from .crowd_blocked import challenge


from .crowd_replay import replay


def observations(case, trial, z):
    row = trial["row"]
    log = trial["log"]
    begin = trial["onset"]
    obs = log.get("observations", [])
    motion = log.get("actions", [])
    shots = [r for r in row["observations"] if r["stage"] == "traffic"]
    t = z["time"]
    feet = z["feet"]
    carry = z["carry"]
    seat = case.chair_y - np.sign(case.chair_y) * z["qpos"][:, -1]
    models = {k: [] for k in people.TRACKS}
    errs = {k: [] for k in people.TRACKS}
    stops = Counter()
    repeated = 0
    claim = bool(row["success"])
    gait = dict(zip(people.PEOPLE, case.people))
    require(
        len(obs) == len(shots) and np.all(np.diff([o["t"] for o in obs]) > 0),
        "head acquisition order",
    )
    for i, (o, f) in enumerate(zip(obs, shots)):
        stamp = o["t"]
        j = round(stamp * 50)
        now = stamp - begin
        require(
            o["loaded"]
            and carry[j]
            and t[j] == stamp
            and abs(stamp - f["t"]) < 2e-5
            and f["camera"] == "head"
            and len(bytes.fromhex(o["sensor_sha256"])) == 32,
            "sensor timestamp/loaded",
        )
        truth = {k: next(scene.pose(p, now))[0][:2] for k, p in gait.items()}
        truth["seat"] = [case.chair_x, seat[j]]
        for k in people.TRACKS:
            if o["hits"][k]:
                errs[k].append(
                    float(np.linalg.norm(np.subtract(o["hits"][k]["xy"], truth[k])))
                )
            est = people.estimate(obs[: i + 1], k, stamp)
            require(est == o["estimates"].get(k), "motion estimate")
            if est:
                models[k].append(est)
                if est["stopped"] and abs(truth[k][1]) < 0.09:
                    stops[k] += 1
                if k == "jade" and est["stopped"]:
                    p = gait[k]
                    extra = scene.ps.clock(p) + p.pause + 0.215 / p.depart + 0.33
                    if extra < now < extra + p.second_pause:
                        repeated += 1
    waits = [action for action in motion if action["kind"] == "yield"]
    released = [a for a in waits if "end" in a]
    if claim:
        require(
            [a["kind"] for a in motion] == ["walk", "yield", "walk", "yield", "walk"]
            and len(released) == 2
            and waits[0]["tracks"] == list(people.PEOPLE)
            and waits[1]["tracks"] == ["seat"],
            "incomplete crossing",
        )
        require(
            np.all(carry[(t >= begin) & (t <= motion[-1]["end"])]), "carrying interval"
        )
    held = []
    valid = True
    for a in waits:
        finish = a.get("end", t[-1])
        mask = (t >= a["t"]) & (t <= finish)
        p = feet[mask]
        drift = float(np.max(np.linalg.norm(p - p[0], axis=1)))
        ends = []
        if "end" in a:
            for k in a["tracks"]:
                ts = a["observed"][k]
                seen = [x for x in obs if x["t"] <= ts]
                require(
                    len(seen) >= 2
                    and seen[-1]["t"] == ts
                    and ts <= finish
                    and seen[-1]["hits"][k]
                    and all(
                        x["estimates"].get(k, {}).get("clearing") for x in seen[-2:]
                    )
                    and any(
                        x["hits"][k] and abs(x["hits"][k]["xy"][1]) < 0.49 for x in seen
                    ),
                    "missing visual clearance",
                )
                if k in gait:
                    lateral = next(scene.pose(gait[k], finish - begin))[0][1]
                    valid = valid and abs(lateral) > 0.48
                else:
                    lateral = float(np.interp(finish, t, seat))
                    valid = (
                        valid and finish > begin + case.withdraw and abs(lateral) > 0.7
                    )
                ends.append(lateral)
        if a["tracks"] == ["seat"]:
            obstructed = np.abs(seat) < 0.25
        else:
            obstructed = np.logical_or.reduce(
                [
                    (t >= begin + scene.ps.clock(p))
                    & (t <= begin + scene.ps.clock(p) + p.pause)
                    for p in case.people
                ]
            )
        held.append(
            dict(
                agents=a["tracks"],
                seconds=round(finish - a["t"], 6),
                # A 50 Hz observation occupies [t, t + 0.02). The final
                # endpoint has no remaining dwell time in this stop.
                during_blockage_s=float(
                    np.count_nonzero(mask & (t < finish) & obstructed) / 50
                ),
                released="end" in a,
                lateral_at_release_m=ends,
                drift_m=drift,
            )
        )
    second = case.people[1].second_pause
    return clean(
        dict(
            observations=len(obs),
            detections={k: len(v) for k, v in errs.items()},
            max_error_m={k: max(v, default=None) for k, v in errs.items()},
            stop_frames={k: stops[k] for k in people.TRACKS},
            second_pause_s=second,
            second_pause_cues=repeated,
            gate_count=len(released),
            clearance_confirmed=valid,
            waits=held,
            smallest_seat_y_m=float(abs(seat).min()),
            final_seat_y_m=float(seat[-1]),
            final_feet_x_m=float(feet[-1, 0]),
        )
    )


def seed_case(plan, key):
    if key == "blocked":
        return challenge(plan)
    return scene.draw(int(key[-2:]), plan["nonce"])


def archive(plan, key, reuse):
    data = read_json(target(key))
    case = seed_case(plan, key)
    require(
        data["case"] == clean(asdict(case)) and data["archive"] == digest(trace(key)),
        "case/trace mismatch " + key,
    )
    row = data["row"]
    require(
        row["seed"] == case.seed
        and row["order"] == ["can"]
        and len(row["legs"]) == 1
        and row["steps"] == round(row["duration_s"] * 500),
        "case header",
    )
    require(row["success"] == (not row["reason"]) and not row["map_loaded"], "status")
    hand = wrist_review(row)
    if row["success"]:
        leg = row["legs"][0]
        require(
            leg["survey"]["label"] == "can"
            and row["completed"] == 1
            and leg["carry_m"] == row["carry_m"]
            and row["carry_m"] > 2.9
            and leg["placement_mm"] < 30
            and not row["dropped"]
            and not row["fall"]
            and not row["collision"]
            and not row["warnings"],
            "mission score",
        )
        require(
            any(
                o["stage"] == "after_release"
                and any(h["label"] == "can" for h in o.get("objects", []))
                for o in row["observations"]
            ),
            "no visual placement",
        )
        require(
            sum(
                e["state"] == "FINAL_STAND" and e["ok"] and e["end"] - e["start"] >= 3
                for e in row["events"]
            )
            == 1,
            "unstable",
        )
    replay_inputs = dict(
        sources={
            s: digest(s)
            for s in (
                "v6/crowd_replay.py",
                "v54/people_verify.py",
                "v6/crowd_blocked.py",
            )
        },
        condition=digest(target(key)),
        plan=digest(target("plan")),
    )
    proof = target("proof_" + key)
    with np.load(trace(key), allow_pickle=False) as z:
        sight = observations(case, data, z)
        if reuse:
            saved = read_json(proof)
            require(saved["inputs"] == replay_inputs, "stale physics results")
            dyn = saved["physics"]
        else:
            dyn = replay(case, data, z, key == "case_00")
            evidence = dict(inputs=replay_inputs, physics=dyn)
            if not proof.exists():
                write(proof, evidence)
            require(read_json(proof) == evidence, "changed motor replay")
        require(
            dyn["steps"] == row["steps"]
            and dyn["states"] == len(z["time"])
            and dyn["warnings"] == row["warnings"],
            "audit timing",
        )
    safety = not any(
        [
            row["fall"],
            row["collision"],
            row["warnings"],
            row["dropped"],
            dyn["person_contact_steps"],
            dyn["chair_contact_steps"],
            dyn["pad_missing_samples"],
        ]
    )
    valid = bool(
        safety
        and row["success"]
        and dyn["source_samples"] > 0
        and dyn["loaded_lane_samples"] > 0
        and dyn["minimum_lift_in_lane_m"] > 0.065
        and dyn["final_stand_samples"] >= 1500
        and not dyn["final_stand_gaps"]
        and sight["clearance_confirmed"]
        and sight["gate_count"] == 2
        and all(item["during_blockage_s"] > 0 for item in sight["waits"])
    )
    return clean(
        dict(
            key=key,
            seed=case.seed,
            source=digest(target(key)),
            replay=digest(proof),
            success=row["success"],
            reason=row["reason"],
            verified_delivery=valid,
            contact_safe=safety,
            collision=row["collision"],
            fall=row["fall"],
            drop=row["dropped"],
            side=row["legs"][0].get("side"),
            carry_m=row["carry_m"],
            duration_s=row["duration_s"],
            wrist=hand,
            vision=sight,
            physics=dyn,
        )
    )


def contrast(data, case):
    # Validate a causal negative control. The intervention is the only input
    # that changes. Until its original withdrawal time, both runs must match.
    start = read_json(target("case_00"))["onset"]
    stop = start + case.withdraw
    with np.load(trace("case_00")) as x, np.load(trace("blocked")) as y:
        idx = x["time"] < stop
        count = int(idx.sum())
        times = np.array_equal(x["time"][idx], y["time"][:count])
        feet = np.array_equal(x["feet"][idx], y["feet"][:count])
        joints = np.array_equal(x["qpos"][idx], y["qpos"][:count]) and np.array_equal(
            x["qvel"][idx], y["qvel"][:count]
        )
        actions = np.array_equal(
            x["ctrl"][: 10 * (count - 1)], y["ctrl"][: 10 * (count - 1)]
        )
        before = bool(times and feet and joints and actions)
    sight = data["vision"]
    denied = bool(
        data["contact_safe"]
        and not data["success"]
        and "crossing still blocked" in (data["reason"] or "")
        and sight["gate_count"] == 1
        and len(sight["waits"]) == 2
        and not sight["waits"][1]["released"]
        and sight["waits"][1]["drift_m"] < 0.01
        and abs(sight["final_seat_y_m"]) < 0.25
        and sight["final_feet_x_m"] < 1.25
        and data["physics"]["minimum_lift_in_lane_m"] > 0.065
    )
    return dict(
        delivered=data["success"],
        stopped_with_can=denied,
        matching_states_before_intervention=before,
        states_compared=count,
        blocked_s=sight["waits"][1]["seconds"] if len(sight["waits"]) > 1 else None,
        row=data,
    )


def results(rows, negative, p):
    dyn = [r["physics"] for r in rows]
    seen = [r["vision"] for r in rows]
    placed = [r for r in rows if r["success"]]
    second = [v for v in seen if v["second_pause_s"] > 0]

    def limits(values):
        values = list(values)
        return [min(values), max(values)] if values else None

    return clean(
        dict(
            source=digest(target("results")),
            code=digest(__file__),
            plan=digest(target("plan")),
            rows_sha=digest(target("review")),
            trials=len(rows),
            passed=sum(r["verified_delivery"] for r in rows),
            deliveries=len(placed),
            layouts=len(set(r["seed"] for r in rows)),
            failures=[r["key"] for r in rows if not r["verified_delivery"]],
            sides=dict(Counter(r["side"] for r in placed)),
            contact_hz=500,
            clearance_hz=25,
            replay_steps=sum(q["steps"] for q in dyn),
            identical_states=sum(q["states"] for q in dyn),
            person_contact_steps=sum(q["person_contact_steps"] for q in dyn),
            chair_contact_steps=sum(q["chair_contact_steps"] for q in dyn),
            collision=sum(bool(r["collision"]) for r in rows),
            fall=sum(r["fall"] for r in rows),
            dropped=sum(r["drop"] for r in rows),
            warning=sum(q["warnings"] for q in dyn),
            min_gap_m={
                k: min(q["sampled_gap_m"][k]["min_m"] for q in dyn)
                for k in dyn[0]["sampled_gap_m"]
            },
            traffic_frames=sum(x["observations"] for x in seen),
            rgbd_comparison=dict(
                frames=dyn[0]["traffic_frames_rerendered"],
                raw_matches=dyn[0]["matching_rgbd"],
                detection_matches=dyn[0]["matching_detection_sets"],
            ),
            worst_detection_m={
                k: max(
                    (
                        v["max_error_m"][k]
                        for v in seen
                        if v["max_error_m"][k] is not None
                    ),
                    default=None,
                )
                for k in people.TRACKS
            },
            identified_stops={
                k: sum(x["stop_frames"][k] > 0 for x in seen) for k in people.TRACKS
            },
            second_pause_trials=len(second),
            second_pauses_identified=sum(v["second_pause_cues"] > 0 for v in second),
            waited_during_blockage=[
                sum(
                    len(v["waits"]) > i and v["waits"][i]["during_blockage_s"] > 0
                    for v in seen
                )
                for i in (0, 1)
            ],
            wait_range_s=[
                limits(v["waits"][i]["seconds"] for v in seen if len(v["waits"]) > i)
                for i in (0, 1)
            ],
            loaded_lane_samples=sum(q["loaded_lane_samples"] for q in dyn),
            loaded_lane_gaps=sum(q["pad_missing_samples"] for q in dyn),
            close_samples=sum(q["closure_samples"] for q in dyn),
            close_gaps=sum(q["closure_support_gaps"] for q in dyn),
            release_samples=sum(q["release_samples"] for q in dyn),
            release_table_gaps=sum(q["release_table_gaps"] for q in dyn),
            stable_gaps=sum(q["final_stand_gaps"] for q in dyn),
            carry_range_m=limits(r["carry_m"] for r in placed),
            placement_mean_mm=(
                np.mean([r["physics"]["placement_mm"] for r in placed])
                if placed
                else None
            ),
            placement_max_mm=max(
                (r["physics"]["placement_mm"] for r in placed), default=None
            ),
            negative=contrast(negative, scene.draw(0, p["nonce"])),
            scope=p["protocol"],
            details="Programmed human gait with randomized motion profiles. Visual identification assumes the shirt colours and circular seat geometry. Gates require observed clearance before leaving double support. No arbitrary mid-step braking. Exact stored-state comparison at 50 Hz and 500 Hz motor replay. Per-object/robot geometric clearance sampled at 25 Hz. Negative control kept separate from delivery counts.",
        )
    )


def verify(check_only=False, resume=False):
    plan = campaign.run(check=True)
    rows = []
    for k in [campaign.name(i) for i in range(campaign.COUNT)] + ["blocked"]:
        cached = check_only or (resume and target("proof_" + k).exists())
        r = archive(plan, k, cached)
        if k != "blocked":
            rows.append(r)
        if not check_only:
            print(
                "REPLAY",
                k,
                r["verified_delivery"],
                r["physics"]["steps"],
                r["physics"]["person_contact_steps"],
                r["physics"]["pad_missing_samples"],
                r["reason"],
                flush=True,
            )
            gc.collect()
            if _TRIM is not None:
                _TRIM(0)
    if not check_only and not target("review").exists():
        write(target("review"), rows)
    require(read_json(target("review")) == rows, "changed per-trial audit")
    report = results(rows, r, plan)
    if not check_only and not target("verify").exists():
        write(target("verify"), report)
    require(read_json(target("verify")) == report, "summary mismatch")
    return report


def check():
    return verify(check_only=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true")
    options.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    guard()
    cv2.setNumThreads(1)
    report = verify(args.check, args.resume)
    print(
        {k: v for k, v in report.items() if k not in ("scope", "details", "negative")},
        flush=True,
    )
    print(
        "HELD",
        report["negative"]["stopped_with_can"],
        report["negative"]["matching_states_before_intervention"],
    )
