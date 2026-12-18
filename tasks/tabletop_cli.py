"""Run an individual trial or a stratified, interruption-safe V2 evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import re
import time
import numpy as np
from scripts.safety import guard, inside
from simulation.tabletop import model
from tasks.tabletop import NAMES, Trial
from vision.yolo import Detector

FIRST = 862001
COUNT = 100


def signature():
    h = hashlib.sha256()
    paths = [inside("checkpoints/" + k) for k in ["tabletop_yolo.pt", "leg_policy.npz"]]
    paths += [inside("training/policy.py")]
    for folder in (
        "tasks",
        "controllers",
        "manipulation",
        "simulation",
        "navigation",
        "vision",
        "configs",
    ):
        paths.extend(
            sorted(f for f in inside(folder).iterdir() if f.suffix in (".py", ".yaml", ".json"))
        )
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def write(path, obj):
    p = inside(path)
    tmp = inside(str(p) + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(p)


def init():
    global M, NET
    M = model()
    NET = Detector()


def case(i):
    return FIRST + i, NAMES[i % len(NAMES)], (-1 if i // len(NAMES) % 2 == 0 else 1)


def job(i):
    seed, name, half = case(i)
    t = Trial(M, seed, name, NET, half)
    row = t.run()
    row["layout_half"] = half
    row["events"] = t.s.events
    return row


def summarize(rows):
    def subset(items):
        wins = [r for r in items if r["success"]]
        return dict(
            n=len(items), successes=len(wins), rate=len(wins) / len(items) if items else None
        )

    stats = subset(rows)
    for col, values in (("target", NAMES), ("side", ["left", "right", None])):
        stats["by_" + col] = {str(v): subset([r for r in rows if r[col] == v]) for v in values}
    stats["count"] = {
        k: sum(bool(r[k]) for r in rows)
        for k in (
            "grasp",
            "lift",
            "carry",
            "place",
            "dropped",
            "fall",
            "environment_collision",
            "warnings",
            "recovery",
        )
    }
    stats["failed"] = [dict(seed=r["seed"], reason=r["reason"]) for r in rows if not r["success"]]
    stats["total_sim_s"] = round(sum(r["duration_s"] for r in rows), 3)
    stats["physics_steps"] = sum(r["physics_steps"] for r in rows)
    for metric, mul, unit in (
        ("placement_error_m", 1000, "placement_mm"),
        ("vision_error_m", 1000, "vision_mm"),
        ("max_slip_m", 1000, "slip_mm"),
        ("max_tilt_deg", 1, "tilt_deg"),
    ):
        a = [r[metric] * mul for r in rows if r["success"] and r[metric] is not None]
        if a:
            stats["successful_" + unit] = {
                "mean": np.mean(a),
                "p95": np.percentile(a, 95),
                "max": max(a),
            }
    return stats


def evaluate(workers, resume):
    if not 1 <= workers <= 16:
        raise ValueError("Choose 1 to 16 workers")
    sig = signature()
    folder = inside(".tmp/v2_eval_" + sig[:16])
    folder.mkdir(exist_ok=True)
    rows = {}
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        pending = {}
        for i in range(COUNT):
            f = inside(folder / f"{i}.json")
            if resume and f.exists():
                saved = json.loads(f.read_text())
                r = saved["row"]
                if saved["signature"] == sig and (r["seed"], r["target"], r["layout_half"]) == case(
                    i
                ):
                    rows[i] = r
                    continue
            pending[pool.submit(job, i)] = i
        for future in as_completed(pending):
            i = pending[future]
            r = rows[i] = future.result()
            write(folder / f"{i}.json", dict(signature=sig, row=r))
            print(
                f'{len(rows):03}/{COUNT}  {r["seed"]} {r["target"]} {r["side"]} {r["success"]} {r["reason"] or ""}',
                flush=True,
            )
    if signature() != sig:
        raise RuntimeError("Evaluation code changed during run. Re-run with a consistent source.")
    rows = [rows[k] for k in range(COUNT)]
    stats = summarize(rows)
    write(
        "outputs/reports/v2_evaluation.json",
        dict(
            signature=sig,
            first_seed=FIRST,
            workers=workers,
            sampling="5 requested classes x 2 front half-planes x 10 layouts. Side chosen online.",
            elapsed_this_invocation_s=round(time.monotonic() - start, 3),
            summary=stats,
            trials=rows,
        ),
    )
    print(json.dumps(stats, indent=2))
    return stats["rate"] >= 0.9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=NAMES, default="can")
    parser.add_argument("--seed", type=int, default=87000)
    parser.add_argument("--name", default="sample")
    parser.add_argument("--half", type=int, choices=[-1, 1])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    guard()
    if opts.evaluate:
        if not evaluate(opts.workers, opts.resume):
            raise SystemExit("Below the 90% goal")
        return
    if not re.fullmatch("[a-z0-9][a-z0-9_]{0,63}", opts.name) or opts.name in (
        "evaluation",
        "recovery",
        "verify",
        "gallery",
    ):
        parser.error("Choose a short lowercase output label such as sample")
    m = model()
    t = Trial(
        m, opts.seed, opts.target, Detector(), opts.half, archive=not (opts.live or opts.smoke)
    )
    if opts.live or opts.smoke:
        from rendering.live import Viewer, StopPreview

        with ExitStack() as stack:
            ui = Viewer(stack, m, t.r.d, "demo", opts.smoke)
            try:
                ui.run(t)
            except StopPreview:
                pass
            finally:
                t.vision.close()
            print("Viewer frames", ui.frames)
        return
    row = t.run()
    t.save_v2(row, opts.name)
    print(
        json.dumps(
            {
                k: row[k]
                for k in (
                    "target",
                    "seed",
                    "side",
                    "duration_s",
                    "success",
                    "reason",
                    "vision_error_m",
                    "placement_error_m",
                    "recovery",
                )
            },
            indent=2,
        )
    )
    if not row["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
