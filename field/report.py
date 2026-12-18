"""Produce auditable descriptive statistics from the immutable trial list and recordings."""

import json
from collections import Counter
import numpy as np
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from autonomy.benchmark import digest
from .cli import PRESETS


def read(stem):
    return json.loads(inside("outputs/reports/" + stem + ".json").read_text())


def count(rows, field):
    result = {}
    for row in rows:
        key = str(field(row))
        v = result.setdefault(key, dict(n=0, success=0))
        v["n"] += 1
        v["success"] += int(row["success"])
    return result


def stats(values):
    x = np.asarray(list(values), float)
    if not x.size:
        return dict(n=0)
    return dict(
        n=len(x),
        min=float(x.min()),
        mean=float(x.mean()),
        max=float(x.max()),
        p95=float(np.percentile(x, 95)),
    )


def single(report):
    rows = report["trials"]
    if report["trials_sha256"] != digest(rows):
        raise ValueError("altered trial set")
    completed = [r for r in rows if r["success"]]
    stages = {
        k: 0
        for k in (
            "VERIFY_GRASP",
            "LIFT_CAN",
            "NAV_GOAL",
            "YIELD",
            "ALIGN_TABLE_B",
            "VERIFY_TABLE_CONTACT",
            "RELEASE_CAN",
            "FINAL_STAND",
            "SUCCESS",
        )
    }
    for r in rows:
        ok = {e["state"] for e in r.get("events", []) if e["ok"]}
        for k in stages:
            stages[k] += int(k in ok)
    moves = [
        r
        for r in rows
        if (r.get("carry_m") or 0) >= 3
        and any(e["ok"] and e["state"] == "ALIGN_TABLE_B" for e in r.get("events", []))
    ]
    without_incident = sum(
        not r.get("collision") and not r.get("dropped") and not r.get("fall")
        for r in moves
    )
    return dict(
        n=len(rows),
        success=len(completed),
        by_state=stages,
        at_least_3m_and_docked=len(moves),
        at_least_3m_docked_without_incident=without_incident,
        success_at_least_3m=sum(r["carry_m"] >= 3 for r in completed),
        success_3_to_5m=sum(3 <= r["carry_m"] <= 5 for r in completed),
        success_stats={
            k: stats(r[k] for r in completed if k in r)
            for k in [
                "duration_s",
                "views",
                "planned_distance_m",
                "carry_m",
                "placement_mm",
                "wait_s",
                "localization_rms_mm",
                "localization_max_mm",
                "max_transport_tilt_deg",
            ]
        },
        by_start_region=count(rows, lambda r: r["seed"] % 4),
        by_perception=count(
            rows,
            lambda r: (r.get("legs") or [r])[0]
            .get("survey", {})
            .get("source", "unseen"),
        ),
        source=count(rows, lambda r: r.get("source")),
        by_target=count(rows, lambda r: r["target"]),
        by_final_arm=count(
            [
                r
                for r in rows
                if r.get("side")
                and any(e["state"] == "REPOSITION" for e in r.get("events", []))
            ],
            lambda r: r["side"],
        ),
        safety=report["summary"]["counters"],
        contacts=sum(len(r.get("collision") or []) for r in rows),
        failures=[
            dict(seed=r["seed"], reason=r["reason"], collision=r.get("collision"))
            for r in rows
            if not r["success"]
        ],
    )


def demo(name):
    stem = "v4_" + name
    r = read(stem)
    with np.load(inside("outputs/traces/" + stem + ".npz"), allow_pickle=False) as t:
        data = []
        for i, k in enumerate(r["legs"]):
            select = (t["cycle"] == i) & t["carry"]
            xy = t["stand_xy"][select]
            data.append(
                dict(
                    label=k["label"],
                    side=k["side"],
                    commanded_path_m=k["carry_m"],
                    sampled_stance_path_m=float(
                        np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
                    ),
                    samples=int(select.sum()),
                    placement_mm=k["placement_mm"],
                    peak_tilt_deg=float(t["tilt"][select].max()),
                    max_slip_mm=float(t["slip"][select].max() * 1000),
                    peak_grip_N=float(t["force"][select].max()),
                    retries=len(k["retries"]),
                )
            )
    return dict(
        seed=r["seed"], sim_s=r["duration_s"], motor_steps=r["steps"], items=data
    )


def paired(original, new):
    a, b = original["trials"], new["trials"]
    if len(a) != len(b) or any(
        (r["seed"], r["order"]) != (s["seed"], s["order"]) for r, s in zip(a, b)
    ):
        raise ValueError("Pairing mismatch")
    return dict(
        transitions=dict(
            Counter(f'{r["completed"]} to {s["completed"]}' for r, s in zip(a, b))
        ),
        gained=[r["seed"] for r, s in zip(a, b) if not r["success"] and s["success"]],
        lost=[r["seed"] for r, s in zip(a, b) if r["success"] and not s["success"]],
        original=original["summary"],
        revised=new["summary"],
    )


def review():
    return dict(
        v31=single(read("v31_evaluation")),
        v4=single(read("v4_evaluation")),
        continuous=paired(read("v4_sequence"), read("v4_reserve")),
        demonstration={n: demo(n) for n in (*PRESETS, "mixed")},
    )


if __name__ == "__main__":
    guard()
    write("outputs/reports/v4_results.json", review())
