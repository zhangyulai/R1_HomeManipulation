"""Independently check RGB-D events, bounded motion references and recovery logs."""

from collections import Counter
import numpy as np
from scripts.check_media import require, digest, read_json
from scripts.safety import guard
from tasks.tabletop_cli import write
from field.verify import outcome
from v52.benchmark import assess
from .wrist_test import report, protocol


def distance(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def review(row):
    """Recompute update/closure conditions from a mission record; no rerendering."""
    log = row["servo"]
    eyes = row["observations"]
    events = row["events"]
    attempts = log["attempts"]
    require(
        (
            log["hz"],
            log["ik_hz"],
            log["block_mm"],
            log["convergence_mm"],
            log["tcp_limit_mm"],
        )
        == (10, 50, 2.5, 1.2, 5.5),
        "servo parameters",
    )
    updates = 0
    correction = []
    errors = []
    seen = set()
    for attempt in attempts:
        cycle = attempt["cycle"]
        leg = row["legs"][cycle]
        label = attempt["label"]
        require(
            label == leg["label"] and attempt["side"] == leg["side"],
            "wrong wrist or object",
        )
        samples = attempt["samples"]
        previous = None
        for i, s in enumerate(samples):
            j = s["frame"]
            observation = eyes[j]
            require(
                j not in seen
                and observation["stage"]
                == s["stage"]
                == ("approach" if i < 10 else "before_close")
                and observation["cycle"] == cycle
                and observation["target"] == label
                and observation["camera"] == attempt["side"] + "_wrist"
                and observation["xyz"] == s["measured"]
                and abs(observation["t"] - s["t"]) < 2e-5,
                "missing wrist evidence",
            )
            seen.add(j)
            if previous is not None:
                require(
                    previous["command"] == s["before"]
                    and s["t"] - previous["t"] >= 0.1 - 2e-5,
                    "noncausal correction",
                )
            prior = np.asarray(s["before"])
            length = distance(s["measured"], prior)
            require(
                length <= 0.012 and abs(length * 1e3 - s["innovation_mm"]) < 1e-6,
                "wrist gate",
            )
            if i >= 10:
                offset = [0.0, 0.0, 0.007 if label == "apple" else 0.0]
                err = distance(np.add(s["measured"], offset), s["tcp"]) * 1e3
                require(abs(err - s["tcp_error_mm"]) < 1e-6, "close residual")
            if "command" in s:
                gain = min(0.76, 0.0025 / max(1e-9, length))
                command = prior + gain * (np.array(s["measured"]) - prior)
                require(
                    abs(s["gain"] - gain) < 1e-9
                    and distance(command, s["command"]) < 1e-9
                    and len(s["joint_goal"]) == 5
                    and np.isfinite(s["joint_goal"]).all(),
                    "bad servo command",
                )
                if "updates" in leg:
                    require(
                        any(
                            all(
                                u[k] == s[k]
                                for k in ("t", "before", "measured", "command")
                            )
                            for u in leg["updates"]
                        ),
                        "wrist command missing from leg",
                    )
                updates += 1
                correction.append(distance(command, prior) * 1e3)
            previous = s
        if attempt["ready"]:
            last = samples[-1]
            require(
                11 <= len(samples) <= 13
                and last["stage"] == "before_close"
                and "command" not in last
                and last["tcp_error_mm"] == attempt["close_error_mm"] <= 5.5
                and last["innovation_mm"] <= 1.2
                and last["t"] == attempt["close_s"],
                "unconfirmed closure",
            )
            errors.append(last["tcp_error_mm"])
        for q in attempt["rejected"]:
            obs = eyes[q["frame"]]
            require(
                q["frame"] not in seen
                and obs["camera"] == attempt["side"] + "_wrist"
                and obs["cycle"] == cycle
                and abs(q["t"] - obs["t"]) < 2e-5,
                "rejected frame",
            )
            seen.add(q["frame"])
    require(
        updates == log["updates"]
        and log["rejected"] == sum(len(a["rejected"]) for a in attempts)
        and log["closures"]
        == sum(e["state"] == "CLOSE_GRIPPER" and e["ok"] for e in events)
        and log["failures"] == sum(not a["ready"] for a in attempts)
        and log["retries"] == sum(e["state"] == "RETRY_GRASP" for e in events),
        "servo counters",
    )
    if row["success"]:
        require(
            len(errors) >= log["closures"] == row["completed"]
            and updates >= 10 * row["completed"]
            and len({a["cycle"] for a in attempts if a["ready"]}) == row["completed"],
            "incomplete feedback",
        )
    return dict(
        attempts=len(attempts),
        updates=updates,
        closures=log["closures"],
        rejected=log["rejected"],
        retries=log["retries"],
        max_correction_mm=max(correction, default=None),
        max_tcp_error_mm=max(errors, default=None),
    )


def check():
    description = read_json(report("plan"))
    sig = digest(report("plan"))
    require(description == protocol(), "challenge protocol")
    trials = []
    for c in description["cases"]:
        f = report(c["key"])
        row = read_json(f)
        require(
            row["case"] == c
            and row["plan_sha256"] == sig
            and row["order"] == c["order"]
            and row["apartment_start"] == c["pose"]
            and row["fault_once"]
            and row["reason"] == assess(dict(row))
            and row["success"] == (row["reason"] is None),
            "changed conditions/score",
        )
        outcome(row, True)
        summary = review(row)
        events = row["events"]

        def at(state, ok):
            return next(
                (
                    i
                    for i, e in enumerate(events)
                    if e["state"] == state and e["ok"] == ok
                ),
                None,
            )

        miss = at("CLOSE_GRIPPER", False)
        missed = bool(
            miss is not None
            and events[miss].get("aborted")
            and "Empty grasp" in events[miss].get("retry", "")
        )
        seq = [
            miss,
            at("RETRY_GRASP", True),
            at("CLOSE_GRIPPER", True),
            at("VERIFY_GRASP", True),
            at("LIFT_CAN", True),
        ]
        lifted = bool(missed and None not in seq and seq == sorted(seq))
        dark = row["blackouts"]
        excluded = [r["frame"] for a in row["servo"]["attempts"] for r in a["rejected"]]
        blocked = len(dark) == 2 and all(
            i in excluded and "xyz" not in row["observations"][i] for i in dark
        )
        shift = None
        if lifted:
            e = events[seq[-1]]
            require(
                e["lift_m"] >= 0.08
                and e["hold_s"] >= 5
                and any(
                    o["stage"] == "retry_search"
                    and events[miss]["end"] <= o["t"] + 1e-5 <= events[seq[2]]["start"]
                    for o in row["observations"]
                ),
                "unverified second grasp",
            )
            moves = [
                q
                for q in row["legs"][0].get("retries", [])
                if q["phase"] == "CLOSE_GRIPPER" and "new_station" in q
            ]
            if moves:
                shift = distance(
                    moves[0]["old_station"][:2], moves[0]["new_station"][:2]
                )
        if row["success"]:
            require(
                blocked and lifted and summary["updates"] >= 20 and shift is not None,
                "fault missing",
            )
        trials.append(
            dict(
                key=c["key"],
                seed=c["seed"],
                label=c["order"][0],
                sha256=digest(f),
                missing_frames=dark,
                first_miss=missed,
                recovered_grasp=lifted,
                shift_m=shift,
                delivered=row["success"],
                reason=row["reason"],
                collision=row["collision"],
                fall=row["fall"],
                dropped=row["dropped"],
                steps=row["steps"],
                **summary
            )
        )
    require(
        len(trials) == len({r["seed"] for r in trials}) == 10
        and set(Counter(r["label"] for r in trials).values()) == {2},
        "balance",
    )
    return dict(
        challenge=description["description"],
        plan_sha256=sig,
        checker=digest("v53/wrist_verify.py"),
        n=len(trials),
        trials=trials,
        **{
            field: sum(int(bool(r[field])) for r in trials)
            for field in (
                "first_miss",
                "recovered_grasp",
                "delivered",
                "collision",
                "fall",
                "dropped",
            )
        },
        **{
            field: sum(r[field] for r in trials)
            for field in ("steps", "updates", "rejected")
        }
    )


if __name__ == "__main__":
    guard()
    result = check()
    write(report("verify"), result)
    print({k: v for k, v in result.items() if k != "trials"})
