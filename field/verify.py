"""Audit the locked trials, raw traces and presentation timestamps independently."""

import json
from collections import Counter
import numpy as np
from scripts.check_media import digest, probe, require
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from autonomy.benchmark import digest as canonical_digest
from rendering.insets import layout
from . import evaluation, frozen, scene, mission
from .cli import PRESETS, MIXED


def read(key):
    return json.loads(inside(f"outputs/reports/{key}.json").read_text())


def outcome(r, modern):
    seed = r["seed"]
    if not r["success"]:
        require(bool(r["reason"]), f"Missing failure reason for {seed}")
        return
    require(
        not any(
            r.get(k)
            for k in (
                "reason",
                "collision",
                "fall",
                "dropped",
                "warnings",
                "benchmark_exception",
            )
        ),
        f"Unsafe success {seed}",
    )
    require(
        len(r["observations"]) == r["views"] == r.get("sensor_frames", r["views"]),
        f"Missing frames {seed}",
    )
    legs = r["legs"] if modern else [r]
    n = len(legs)
    events = [e for e in r["events"] if e["ok"]]
    hits = Counter(e["state"] for e in events)
    for stage in (
        "SEARCH",
        "NAV_SOURCE",
        "NAV_GOAL",
        "SURVEY_B",
        "YIELD",
        "ALIGN_TABLE_B",
        "CLOSE_GRIPPER",
        "VERIFY_GRASP",
        "LIFT_CAN",
        "VERIFY_TABLE_CONTACT",
        "RELEASE_CAN",
        "FINAL_STAND",
    ):
        require(hits[stage] >= n, f"Missed {stage} in {seed}")
    require(hits["SUCCESS"] == hits["VERIFY_DELIVERY"] == 1, "end event")
    for e in events:
        if e["state"] == "LIFT_CAN":
            require(e["hold_s"] >= 5 and e["lift_m"] > 0.08, "lift duration")
        if e["state"] == "FINAL_STAND":
            require(e["end"] - e["start"] >= 3, "stand duration")
    for i, leg in enumerate(legs):
        require(
            leg["placement_mm"] < 30 and leg["carry_m"] > 2.9, f"missed delivery {seed}"
        )
        require(
            leg["survey"]["name"] == leg["target"] and len(leg["updates"]) >= 10,
            "visual servo",
        )
        wrist = leg["side"] + "_wrist"
        require(
            any(
                o["camera"] == wrist
                and o["stage"] == "before_close"
                and o.get("cycle", 0) == i
                for o in r["observations"]
            ),
            f"wrist evidence {seed}",
        )
        if modern:
            require(
                leg["survey"]["label"] == r["order"][i] == leg["label"]
                and leg["open_slots"] > 0,
                "unverified target",
            )
    if modern:
        require(
            r["completed"] == len(r["order"]) == n and len(r["traffic"]) >= 2 * n - 1,
            "missing deliveries",
        )
        require(
            sum(r["odometry"]["frames"].values()) == r["views"], "odometry input count"
        )
        require(
            np.isfinite(r["localization_max_mm"])
            and r["localization_max_mm"] >= r["localization_rms_mm"] >= 0,
            "localization",
        )
        require(
            sum(bool(w.get("predicted_clearance_m")) for w in r["windows"])
            >= 2 * n - 1,
            "unverified crossing",
        )


def batch(key):
    modern = key == "v4"
    drv = evaluation if modern else frozen
    plan = read(key + "_plan")
    a = read(key + "_evaluation")
    require(
        plan == drv.protocol() and a["signature"] == canonical_digest(plan),
        "signed inputs " + key,
    )
    rows = a["trials"]
    require(len(rows) == len(plan["cases"]) == 300 and not a.get("pilot"), "batch size")
    require(
        a["trials_sha256"] == canonical_digest(rows)
        and a["summary"] == drv.aggregate(rows),
        "aggregation " + key,
    )
    groups = Counter()
    for case, r in zip(plan["cases"], rows):
        k = r["seed"]
        require(
            dict(seed=k, target=r["target"], **r["settings"]) == case
            and type(r["success"]) is bool,
            "locked case",
        )
        groups[r["target"], r["settings"]["level"]] += 1
        if "benchmark_exception" not in r:
            start, pts, src = scene.episode(k, r["target"])
            require(
                np.max(abs(start - r["initial_stance"])) <= 0.015001
                and pts == r["layout"]
                and src == r["source"],
                f"initial layout {k}",
            )
            require(r["steps"] == round(r["duration_s"] * 500), "clock")
        outcome(r, modern)
    require(len(groups) == 15 and set(groups.values()) == {20}, "allocation")
    s = a["summary"]
    result = {
        k: s[k]
        for k in (
            "passed",
            "failed",
            "n",
            "rate",
            "steps",
            "duration_s",
            "counters",
            "by_level",
            "by_target",
            "meets_goal",
        )
    }
    result["failure_counts"] = dict(
        Counter(r["reason"] for r in rows if not r["success"])
    )
    result.update(plan_sha256=a["signature"], trials_sha256=a["trials_sha256"])
    return result, {r["seed"] for r in rows}


def recording(name, control):
    stem = "v4_" + name
    r = read(stem)
    require(
        r["control_sha256"] == control
        and r["success"]
        and (r["seed"], r["order"], r["fault_injected"])
        == (MIXED if name == "mixed" else PRESETS[name]),
        "mission identity",
    )
    require(r["layout"] == mission.layout(r["seed"], r["order"])[1], "demo reset")
    outcome(r, True)
    a = r["physics"]
    require(
        a["success"]
        and a["steps"] == a["live_steps"] == r["steps"] == round(r["duration_s"] * 500),
        "motor replay coverage",
    )
    require(a["timestep_s"] == 0.002 and a["gravity"] == [0, 0, -9.81], "physics")
    require(
        max(
            a[k]
            for k in (
                "max_qpos_error",
                "max_qvel_error",
                "max_clock_error",
                "max_unactuated_force",
                "max_qfrc_applied",
                "max_xfrc_applied",
                "max_control_excess",
            )
        )
        <= 1e-12
        and max(a["max_joint_excess"]) < 1e-5,
        "dynamics",
    )
    if name == "recovery":
        attempt = r["legs"][0]["retries"][0]
        require(
            np.linalg.norm(np.subtract(attempt["new_station"], attempt["old_station"]))
            > 0.01,
            "no replan after miss",
        )
    with np.load(inside("outputs/traces/" + stem + ".npz"), allow_pickle=False) as tr:
        time = tr["time"]
        require(
            len(time) == r["steps"] // 10 + 1
            and np.max(abs(time - np.arange(len(time)) / 50)) < 1e-6,
            "50 Hz trace",
        )
        require(
            tr["odom"].shape == (len(time), 3)
            and np.isfinite(tr["qpos"]).all()
            and tr["phase"][-1] == "SUCCESS",
            "complete trace",
        )
        err = 1000 * np.linalg.norm(tr["odom"][:, :2] - tr["stand_xy"], axis=1)
        require(
            abs(err.max() - r["localization_max_mm"]) < 1e-6
            and abs(np.mean(err**2) ** 0.5 - r["localization_rms_mm"]) < 1e-6,
            "odometry metrics",
        )
        require(
            np.array_equal(tr["label"], np.array(r["order"])[tr["cycle"]])
            and np.all(np.isin(np.diff(tr["cycle"]), [0, 1])),
            "item sequence",
        )
        require(
            set(np.unique(tr["grid"])) == {0, 1, 2, 3}
            and np.all(np.diff(tr["grid_time"]) >= 0)
            and np.isfinite(tr["paths"]).any(),
            "map telemetry",
        )
        require(
            np.all(tr["table"][-151:, 1]) and np.max(tr["force"][-151:]) < 0.02,
            "stationary ungripped delivery",
        )
        cart = np.c_[
            tr["qpos"][:, -1] - 0.32,
            np.full(len(time), scene.environment(r["seed"])["rail"]),
        ]
        gap = float(np.min(np.linalg.norm(tr["stand_xy"] - cart, axis=1)))
        require(gap > 0.5, "cart proximity")
    return dict(
        duration_s=r["duration_s"],
        steps=r["steps"],
        items=r["completed"],
        support=True,
        matched=True,
        minimum_center_separation_m=gap,
        control_images_sha256=digest(f"outputs/images/{stem}_control.png"),
    )


def movie(name, decode):
    stem = "v4_" + name
    v = read(stem + "_video")
    r = read(stem)
    path = inside(f"outputs/videos/{stem}.mp4")
    sources = dict(
        sha256=path,
        still_sha256=f"outputs/images/{stem}.png",
        source_sha256=f"outputs/traces/{stem}.npz",
        trial_sha256=f"outputs/reports/{stem}.json",
        renderer_sha256="field/film.py",
        hud_sha256="autonomy/hud.py",
        shared_renderer_sha256="autonomy/film.py",
        screen_sha256="rendering/whole_table.py",
        player_sha256="rendering/tabletop.py",
        insets_sha256="rendering/insets.py",
        robot_sha256="assets/robots/r1/r1.xml",
        scene_builder_sha256="field/scene.py",
        rig_sha256="field/rig.py",
        objects_sha256="field/objects.py",
        table_sha256="simulation/tabletop.py",
        layout_sha256="autonomy/tables.py",
    )
    for key, p in sources.items():
        require(v[key] == digest(p), str(p))
    require(
        v["file"] == path.name
        and v["ok"]
        and v["order"] == r["order"]
        and v["seed"] == r["seed"],
        "video identity",
    )
    require(
        v["insets"] == layout()
        and v["synchronized_views"] == 4
        and v["grid"]["future_frames"] == 0
        and v["grid"]["pose"] == "odom",
        "camera synchronization",
    )
    require(
        v["fps"] == 30
        and v["start_s"] == 0
        and abs(v["end_s"] - r["duration_s"]) < 1e-6
        and v["frames"] == round(r["duration_s"] * 30) + 1 == v["probe"]["frames"],
        "video clock",
    )
    pos = 0
    for part in v["segments"]:
        require(
            pos == part["first"]
            and part["frames"] > 0
            and part["stop"] == pos + part["frames"],
            "missing video frames",
        )
        pos = part["stop"]
    require(pos == v["frames"] and v["probe"]["continuous"], "coverage")
    if decode:
        print("Decoding", path.name, flush=True)
        require(probe(path) == v["probe"], "frame timestamp verification")
    return dict(
        frames=pos,
        sha256=v["sha256"],
        insets=len(v["insets"]),
        grid_snapshots=v["grid"]["observations"],
    )


def sequence_result(used, revised=False):
    from . import sequence, reserve

    stem = "v4_reserve" if revised else "v4_sequence"
    module = reserve if revised else sequence

    a = read(stem)
    p = read(stem + "_plan")
    require(
        p == module.plan() and a["signature"] == canonical_digest(p),
        "multi-item plan",
    )
    rows = a["trials"]
    require(
        len(rows) == 15
        and a["trials_sha256"] == canonical_digest(rows)
        and a["summary"] == sequence.summarize(rows),
        "multi-item report",
    )
    for r, c in zip(rows, p["cases"]):
        require(
            all(r[k] == v for k, v in c.items()) and r["seed"] not in used,
            "multi-item identity",
        )
        outcome(r, True)
    return a["summary"]


def verify(decode=True):
    from . import page, report

    guard()
    first, u = batch("v31")
    second, v = batch("v4")
    require(not (u & v), "overlapping seeds")
    extra = sequence_result(u | v)
    reserved = sequence_result(u | v, True)
    metrics = report.review()
    require(metrics == read("v4_results"), "stale statistics")
    from . import archive as capture

    archive = read("v4_archive")
    require(
        archive["complete"]
        and archive["ok"]
        and archive["readback_ok"]
        and archive["control_sha256"] == evaluation.signature(),
        "independent capture mismatch",
    )
    require(
        archive["archive_code_sha256"] == digest("field/archive.py")
        and archive["replay_code_sha256"] == digest("field/replay.py"),
        "stale sensor verification",
    )
    for label in PRESETS:
        trial = archive["runs"][label]
        require(all(trial["readback_checks"].values()), "raw frame readback")
        for attr, files in [
            ("sha256", capture.files(label)),
            ("original_sha256", capture.originals(label)),
        ]:
            for k, path in files.items():
                require(trial[attr][k] == digest(path), f"changed capture {path}")
    replay = read("v4_replay")
    require(
        replay["replay_sha256"] == digest("field/replay.py"), "replay implementation"
    )
    require(
        replay["summary"]["perception_matched"]
        == replay["summary"]["exposures"]
        == 250,
        "control exposures",
    )
    for record in replay["runs"].values():
        require(
            all(
                record["checks"][k]
                for k in (
                    "successful_delivery",
                    "signature",
                    "inputs_unchanged",
                    "odometry_metrics",
                    "perception",
                    "support",
                    "measurements",
                )
            ),
            "measurement verification",
        )

    s = evaluation.signature()
    demos = {}
    for label in PRESETS:
        a = recording(label, s)
        a.update(movie(label, decode))
        demos[label] = a
    from . import packing

    extra_video = recording("mixed", packing.signature())
    extra_video.update(movie("mixed", decode))
    mixed = read("v4_mixed")
    expected = next(r for r in read("v4_reserve")["trials"] if r["seed"] == MIXED[0])
    require(
        mixed["reserve"] and all(mixed[k] == v for k, v in expected.items()),
        "mixed regression differs",
    )
    require({leg["side"] for leg in mixed["legs"]} == {"left", "right"}, "both hands")
    demos["mixed"] = extra_video
    html = page.render(
        read("v4_demo"),
        {k: read(n) for k, n in page.REPORTS.items()},
        read("v4_demo_video"),
    )
    require(inside("field.html").read_text() == html, "stale offline page")
    return dict(
        ok=bool(replay["ok"]),
        integrity=True,
        exact_rgb_replay=replay["ok"],
        lossless_archive_verified=archive["readback_ok"],
        replicated_trajectories=archive["ok"],
        archive_first_rgb_identical=archive["all_retained_checks_match"],
        rgb_diagnostics=replay["summary"],
        control_sha256=s,
        v31=first,
        v4=second,
        sequences=extra,
        packing=reserved,
        demos=demos,
        page_sha256=digest("field.html"),
        evidence={
            k: digest(f"outputs/reports/v4_{k}.json")
            for k in (
                "replay",
                "replay_initial",
                "results",
                "archive",
                "odometry",
                "planes",
                "loop",
                "pilot",
                "variants_initial",
            )
        },
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--media-only",
        action="store_true",
        help="Check all decoded frames while trial batches are running",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse a complete timestamp check only if every media digest matches",
    )
    args = parser.parse_args()
    if args.media_only:
        guard()
        data = {name: movie(name, True) for name in PRESETS}
        write(
            "outputs/reports/v4_decoded.json",
            dict(media=data, checker_sha256=digest("scripts/check_media.py")),
        )
        print(data)
        return
    if args.resume:
        stored = read("v4_decoded")
        require(
            stored["checker_sha256"] == digest("scripts/check_media.py")
            and stored["media"] == {name: movie(name, False) for name in PRESETS},
            "changed decoder or video",
        )
    output = verify(decode=not args.resume)
    write("outputs/reports/v4_verify.json", output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
