"""Independent zero-prior missions. No first-visit or stored map is opened here."""

import argparse, traceback, secrets
from unittest.mock import patch
import cv2
import numpy as np
from vision.yolo import Detector
from scripts.safety import guard
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from autonomy.benchmark import digest as canonical
from field.verify import outcome
from v5.mission import Mission as Panoramic
from v5.benchmark import TARGETS, score
from v5.navigation import Routes
from v51.core import Base
from v51.survey import clean
from v51.stream import Streaming
from v53 import traffic, scene, timing, wrist, wrist_verify
from .homes import path, setup, apartment, release
from .mission import oscillator, contacts
from . import lock


class Empty(Streaming, Base):
    """Search from the surveyed entry region. Acquire more views on demand."""

    def explore(self):
        Panoramic.explore(self)

    def forward_lane(self):
        observe = self.nav.observe

        def watch(stage="local_map"):
            frame, seen = observe(stage)
            if stage == "lounge" and self.r.carrying:
                for _ in range(20):
                    if self.nav.grid.track:
                        break
                    self.r.hold(0.44, self.r.phase)
                    frame, seen = observe("traffic")
            return frame, seen

        with patch.object(self.nav, "observe", watch):
            super().forward_lane()


def create(c, net, archive=False, verbose=False):
    cv2.setRNGSeed(c["key"])
    with setup(c["home"]), oscillator(c["phase"]), scene.assembly(
        "visitor"
    ), scene.auditor("visitor"):
        t = Empty(
            c["seed"], c["order"], net, np.asarray(c["pose"]), verbose, archive, archive
        )
    require(
        not t.nav.grid.static.any() and not t.nav.memory.recalled and t.atlas is None,
        "expected empty map",
    )
    t.fault_once = c["miss"]
    t.nav.time_guard = dict(discarded=0, commits=[])
    motion = scene.Motion(t, 0.0, "visitor")
    with patch.object(Routes, "crossing", timing.crossing):
        traffic.install(t, "visitor")
    tracker = t.nav.grid.courier

    def reject_foreground(frame, points, v, u, now):
        if t.r.carrying:
            points = points.copy()
            near = np.linalg.norm(points[:, :2] - t.odom.stance[:2], axis=1) < 0.56
            points[near, 2] = -1.0
        return tracker(frame, points, v, u, now)

    t.nav.grid.courier = reject_foreground
    wrist.install(t)
    counter = contacts(t, c)
    execute = t.run

    def run():
        with setup(c["home"]), motion.active():
            r = execute()
        r.update(
            case=c,
            key=c["key"],
            home=c["home"],
            person_audit=counter,
            initial_cells=0,
            timing=t.nav.time_guard,
            mode="empty",
            guarded_crossings=[
                dict(start=x["start"], end=x["end"], success=True, loaded=x["loaded"])
                for x in r["visitors"]["passes"]
            ],
            perturbation=motion.result(),
        )
        return r

    t.run = run
    return t


def assess(r):
    why = score(dict(r, success=r["physical_success"], reason=r["physical_reason"]))
    if why:
        return why
    if r["person_audit"]["samples"] != r["steps"] or r["person_audit"]["contact_steps"]:
        return "human contact monitor"
    if not r["servo"]["closures"] or not r["servo"]["updates"]:
        return "missing wrist feedback"
    if r["case"]["miss"] and r["servo"]["retries"] < 1:
        return "missing regrasp"
    if r["initial_cells"] != 0 or r["map_loaded"] or r["registration"] is not None:
        return "prior data"
    if not any(p["loaded"] for p in r["visitors"]["passes"]):
        return "missing loaded crossing"


def simulate(c, net, verbose=False):
    t = create(c, net, verbose=verbose)
    r = t.run()
    r.update(physical_success=r["success"], physical_reason=r["reason"])
    r["reason"] = assess(r)
    r["success"] = r["reason"] is None
    return clean(r)


def draw(nonce):
    rng = np.random.default_rng(nonce)
    seeds = rng.choice(np.arange(120001, 990000), size=100, replace=False)
    cases = []
    for i in range(10):
        labels = list(rng.permutation(TARGETS))
        for j in range(10):
            seed = int(seeds[10 * i + j])
            h = apartment(i, seed, nonce)
            h["pose"] = rng.uniform(
                [-0.99, -0.24, -np.pi], [-0.48, 0.44, np.pi]
            ).tolist()
            cases.append(
                dict(
                    seed=seed,
                    pose=h["pose"],
                    home=h,
                    key=541000 + 10 * i + j,
                    index=i,
                    kind="visitor",
                    order=[str(labels[j % 5])],
                    phase=float(rng.uniform(-np.pi, np.pi)),
                    miss=j in [2, 8],
                )
            )
    return cases


def protocol():
    files = lock.dependencies()
    for f in (
        "v54/cold.py",
        "v54/mission.py",
        "checkpoints/leg_policy.npz",
        "checkpoints/tabletop_yolo.pt",
    ):
        files[f] = digest(f)
    f = path("cold_plan")
    if not f.exists():
        nonce = secrets.randbits(31)
        write(
            f,
            dict(
                nonce=nonce,
                sources=files,
                cases=draw(nonce),
                policy="100 fresh zero-prior missions, 10 fixture families, unique random scene seeds. Same shell, changing screens, task tables, objects, lighting, soundless head and wrist RGB-D, full heading from central entry zone. A pedestrian has a fresh phase on each reset. Stationary receiver. 20 open-finger faults. Do not replace failures. Thresholds 95% delivery, 98% target search, 95% recovery and no falls or visitor contacts. Floor recall scored separately on dedicated survey missions.",
            ),
        )
    p = read_json(f)
    require(
        p["sources"] == files and p["cases"] == draw(p["nonce"]), "locked cold protocol"
    )
    return p


def trial(c, sig):
    f = path("empty_" + str(c["key"]))
    if not f.exists():
        try:
            r = simulate(c, lock.NET)
        except Exception as ex:
            r = dict(
                case=c,
                key=c["key"],
                seed=c["seed"],
                order=c["order"],
                success=False,
                reason=str(ex),
                exception=traceback.format_exc(),
            )
        write(f, dict(signature=sig, sha256=canonical(r), row=r))
        release()
    raw = read_json(f)
    r = raw["row"]
    require(
        raw["signature"] == sig and r["case"] == c and raw["sha256"] == canonical(r),
        "stale cold result",
    )
    return (
        r["key"],
        r["success"],
        r["reason"],
        r.get("duration_s"),
        r.get("collision", [])[:1],
    )


def check():
    p = protocol()
    sig = canonical(p)
    rows = []
    for c in p["cases"]:
        d = read_json(path("empty_" + str(c["key"])))
        r = d["row"]
        require(
            r["case"] == c and d["signature"] == sig and d["sha256"] == canonical(r),
            "wrong input",
        )
        outcome(r, True)
        if not r.get("exception"):
            require(
                r["initial_cells"] == 0
                and not r["map_loaded"]
                and r["registration"] is None
                and r["apartment_start"] == c["pose"],
                "not cold",
            )
            require(
                r["reason"] == assess(r) and r["success"] == (r["reason"] is None),
                "wrong outcome",
            )
            require(
                r["steps"]
                == round(r["duration_s"] * 500)
                == r["person_audit"]["samples"],
                "step count",
            )
        else:
            require(not r["success"], "exception accepted")
        if r["success"]:
            wrist_verify.review(r)
        rows.append(r)

    def stats(group):
        found = sum(
            any(
                l.get("survey") and l["survey"]["label"] == r["order"][0]
                for l in r.get("legs", [])
            )
            for r in group
        )
        return dict(n=len(group), passed=sum(r["success"] for r in group), found=found)

    return dict(
        signature=sig,
        rows_sha256=canonical(rows),
        summary=dict(
            **stats(rows),
            by_label={
                x: stats([r for r in rows if r["order"] == [x]]) for x in TARGETS
            },
            by_layout=[stats(rows[10 * i : 10 * i + 10]) for i in range(10)],
            faults=stats([r for r in rows if r["case"]["miss"]]),
            steps=sum(r.get("steps", 0) for r in rows),
            visits=sum(r.get("views", 0) for r in rows),
            crossings=sum(len(r.get("traffic_passes", [])) for r in rows),
            contact_steps=sum(
                r.get("person_audit", {}).get("contact_steps", 0) for r in rows
            ),
            failures=[[r["key"], r["reason"]] for r in rows if not r["success"]],
            **{
                k: sum(bool(r.get(k)) for r in rows)
                for k in ("fall", "collision", "exception", "dropped")
            }
        ),
    )


if __name__ == "__main__":
    guard()
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, choices=range(100))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    if a.pilot is not None:
        c = draw(901211)[a.pilot]
        r = simulate(c, Detector(), True)
        write(path("pilot_zero_" + str(a.pilot)), r)
        print(c["order"], r["success"], r["reason"])
    else:
        p = protocol()
        sig = canonical(p)
        print("LOCK", sig, flush=True)
        if not a.check:
            lock.execute([(c, sig) for c in p["cases"]], a.workers, trial)
        result = check()
        f = path("cold")
        if not a.check and not f.exists():
            write(f, result)
        require(result == read_json(f), "changed score")
        print(result["summary"])
