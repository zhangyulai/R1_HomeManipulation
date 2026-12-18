"""Physical cold start in a changed apartment. No in-episode object edits."""

from argparse import ArgumentParser
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from controllers.locomotion import rot
from field import scene
from field.rig import settings
from scripts.safety import inside, guard
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from vision.yolo import Detector
from v51 import revisit, world, survey
from .adapt import Adaptive


def relocate(seed):
    """Return a clearance-checked, reachable opposite worktop position at reset."""
    env = scene.environment(seed)
    start, props, old = scene.episode(seed, "can")
    new = {"A": "C", "C": "A"}[old]
    before = props.pop("can")
    heading = settings(seed)["angles"][new]
    for forward in (-0.194, -0.23, -0.13):
        for lateral in (0.06, -0.09, 0.23, -0.26, 0.36, -0.40, 0.428):
            point = env[new] + rot(heading) @ [forward, lateral]
            if min(np.linalg.norm(point - p[:2]) for p in props.values()) > 0.24:
                props["can"] = [*point, 0.0]
                return dict(before=before, after=props["can"], source=old, other=new), (
                    start,
                    props,
                    new,
                )
    raise ValueError("no free placement")


def construct(net, seed, key, delta, drop, verbose=False, previous=None, miss=False):
    setup, episode = relocate(seed)
    origin = world.spawn(seed, key)
    env = scene.environment(seed)
    before = env["B"]
    after = before + delta
    # These two temporary overrides only exist during model compilation and reset.
    # The receiver body, pot, leaves, graphics and collision proxies all move.
    prior = None
    if previous:
        data = read_json(previous)
        require(
            data["success"]
            and data["localized"]
            and data["physics"]["success"]
            and data["seed"] == seed,
            "invalid previous episode",
        )
        prior = data["next_session"]
    with patch.object(scene, "environment", lambda s: dict(env, B=after)), patch.object(
        scene, "episode", lambda s, target: (episode)
    ):
        task = Adaptive(
            seed, ["can"], net, origin, verbose, audit=True, prior_update=prior
        )
    if miss:
        # Inherited one-shot gripper opening fault. Fingers remain open at the
        # first closure. No dynamics or sensor return is changed.
        task.fault_once = True
    spec = dict(
        object=setup,
        old_table=before,
        new_table=after,
        shift=delta,
        drop=drop,
        miss=miss,
        parent=previous.name if previous else None,
        parent_sha256=digest(previous) if previous else None,
        spawn_key=key,
    )
    blackouts = []
    if drop:
        base = task.vision.sensor

        def impaired(frame, stage):
            f = base(frame, stage)
            t = task.r.d.time
            if stage == "approach" and (not blackouts or t - blackouts[0] < 0.22):
                blackouts.append(float(t))
                return replace(
                    f, rgb=np.zeros_like(f.rgb), depth=np.full_like(f.depth, 0.025)
                )
            return f

        task.vision.sensor = impaired
    return task, spec, blackouts


def analyze(row):
    spec = row["spec"]
    reset = np.asarray(row["apartment_start"])

    def house(xy):
        return reset[:2] + rot(reset[2]) @ np.asarray(xy[:2])

    track = row["receiver"]
    leg = row["legs"][0]
    receiver = track["current"]
    summary = dict(
        control_replay=row["physics"]["success"],
        restored_receiver=row["prior_applied"],
        completed_replan=max([q["reroute_m"] for q in track["approaches"]] + [0.0]),
        complete=row["success"]
        and row["localized"]
        and row.get("physics", {}).get("success", False),
        detected_moves=len(track["changes"]),
        supported_rescans=sum(
            e["stage"] == "retry_search" for e in row["observations"]
        ),
        counters=len(leg["visited"]),
        actual_table_change_m=float(np.linalg.norm(spec["shift"])),
    )
    for ev in leg.get("retries", []):
        if "old_station" in ev:
            summary["grasp_retreat_m"] = float(
                np.linalg.norm(
                    np.subtract(ev["old_station"][:2], ev["new_station"][:2])
                )
            )
    if track["changes"]:
        event = track["changes"][0]
        summary.update(
            measured_table_change_m=event["distance_m"],
            before_crossing=bool(
                track["approaches"] and event["t"] <= track["approaches"][0]["t"]
            ),
        )
    if receiver:
        summary["current_table_error_mm"] = float(
            np.linalg.norm(house(receiver["desk"]) - spec["new_table"]) * 1000
        )
    if "survey" in leg:
        summary["can_error_mm"] = float(
            np.linalg.norm(house(leg["survey"]["xyz"]) - spec["object"]["after"][:2])
            * 1000
        )
    if "destination" in leg:
        actual = house(leg["destination"])
        summary.update(
            delivered_house_xy=actual.tolist(), placement_error_mm=leg["placement_mm"]
        )
    return summary


def report(name):
    if not name.replace("_", "").isalnum():
        raise ValueError("invalid label")
    return inside("outputs/reports/v52_adapt_" + name + ".json")


def run(net, seed, key, delta, drop, name, verbose, parent=None, miss=False):
    previous = report(parent) if parent else None
    if name == parent:
        raise ValueError("Do not overwrite the parent")
    task, spec, blackouts = construct(
        net, seed, key, delta, drop, verbose, previous, miss
    )
    row = survey.clean(revisit.assess(task.run()))
    row.update(
        spec=survey.clean(spec),
        blackouts=blackouts,
        source={p: digest(p) for p in ("v52/adapt.py", "v52/adapt_test.py")},
    )
    row["adaptation"] = analyze(row)
    write(report(name), survey.clean(row))
    print("ADAPT", name, row["reason"], row["adaptation"], flush=True)
    return row


if __name__ == "__main__":
    guard()
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("--key", type=int, default=8510000)
    p.add_argument("--seed", type=int, default=8510)
    p.add_argument("--shift", type=float, nargs=2, default=[0.36, 0.09])
    fault = p.add_mutually_exclusive_group()
    fault.add_argument("--drop", action="store_true")
    fault.add_argument("--miss", action="store_true")
    p.add_argument(
        "--from-update", help="Load the receiver saved by this V5.2 report label"
    )
    p.add_argument("--verbose", action="store_true")
    o = p.parse_args()
    if not o.name.replace("_", "").isalnum():
        p.error("invalid label")
    row = run(
        Detector(),
        o.seed,
        o.key,
        o.shift,
        o.drop,
        o.name,
        o.verbose,
        o.from_update,
        o.miss,
    )
    if not row["adaptation"]["complete"]:
        raise SystemExit(row["reason"] or "failed")
