"""Independent V4 replication with exact, controller-side RGB-D archives.

    source ./runtime.env
    python -m field.archive                  # collect missing runs, then verify
    python -m field.archive --name demo      # limit collection and checks
    python -m field.archive --verify         # read-only inputs, no rendering or stepping

Each outputs/sensors/v4_<name>.npz contains rgb_0000, depth_0000, K_0000, ...
in exposure order. Same-clock frames have their own entries. These are NEW
measurements, not an archive of the first run. The original reports, traces,
images and v4_replay.json remain untouched.
"""

import argparse
import gc
import hashlib
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import mujoco as mj
import numpy as np
from PIL import Image

from autonomy.benchmark import _canonical
from scripts.check_media import digest, read_json, require
from scripts.safety import ROOT, guard, inside
from tasks.tabletop_cli import write
from vision.detector import Frame
from vision.yolo import Detector
from . import cli, replay
from .evaluation import signature
from .localization import Odometry
from .mission import Mission
from .navigation import OnlineMap, Traffic, corner
from .objects import model
from .perception import Eyes
from .planes import free_slots

OUTPUT = "outputs/reports/v4_archive.json"
FOLDER = "outputs/sensors"
FORMAT = "independent-controller-inputs-1"
FIELDS = ("rgb", "depth", "K")
CLOCK = ("time", "qpos", "qvel", "ctrl")
META = ("t", "cycle", "camera", "stage", "target", "origin", "rotation")


def files(name):
    prefix = inside(FOLDER) / ("v4_" + name)
    return {
        key: inside(str(prefix) + suffix)
        for key, suffix in dict(
            frames=".npz", trace="_trace.npz", sheet="_control.png", manifest=".json"
        ).items()
    }


def originals(name):
    return dict(
        trace=inside(f"outputs/traces/v4_{name}.npz"),
        report=inside(f"outputs/reports/v4_{name}.json"),
        sheet=inside(f"outputs/images/v4_{name}_control.png"),
    )


def array_hash(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def put(out, key, arr):
    a = np.ascontiguousarray(arr)
    with out.open(key + ".npy", "w", force_zip64=True) as stream:
        np.lib.format.write_array(stream, a, allow_pickle=False)


def collect(name, net, control):
    dest = files(name)
    if dest["manifest"].exists():
        print(name, "using existing independent archive", flush=True)
        return
    require(not any(p.exists() for p in dest.values()), "Incomplete archive; no data overwritten")
    original = originals(name)
    reference = read_json(original["report"])
    seed, order, miss = cli.PRESETS[name]
    require(
        (seed, order, miss) == (reference["seed"], reference["order"], reference["fault_injected"])
        and control == reference["control_sha256"],
        "Original mission/configuration mismatch",
    )
    print("Recording independent run", name, seed, order, "miss", miss, flush=True)
    with tempfile.TemporaryDirectory(dir=inside(".tmp"), prefix="field-archive-") as temp:
        staging = {k: inside(temp) / v.name for k, v in dest.items()}
        task = Mission(seed, order, net, verbose=False, audit=True, archive=True)
        task.fault_once = miss
        eyes, robot = task.vision, task.r
        observe = eyes.observe
        monitor = robot.monitor
        imu = []
        hashes = []

        def motion_sample():
            d = robot.d
            # The odometer consumes encoder positions/rates plus IMU and sole
            # contact counts. Record its independent inputs at every 50 Hz tick.
            pairs = d.contact.geom
            support = pairs[np.any(pairs == task.odom.floor, axis=1)]
            imu.append(
                np.r_[
                    d.sensor("imu_gyro").data,
                    d.sensor("imu_accel").data,
                    [np.count_nonzero(support == g) for g in task.odom.feet],
                ]
            )

        def monitored():
            monitor()
            motion_sample()

        motion_sample()
        robot.monitor = monitored
        with ZipFile(staging["frames"], "x", compression=ZIP_DEFLATED, compresslevel=1) as out:

            def capture(d, cam, stage):
                # Eyes.observe already applied the shutter, depth noise and pose
                # estimation. Copy no rendered pixels from the presentation film.
                frame = observe(d, cam, stage)
                j = len(hashes)
                record = {}
                for key in FIELDS:
                    a = getattr(frame, key)
                    record[key] = array_hash(a)
                    put(out, f"{key}_{j:04d}", a)
                hashes.append(record)
                out.fp.flush()
                if eyes.gallery and eyes.gallery[-1][0] is frame:
                    # Only RGB is needed later by the live contact sheet. Avoid
                    # retaining per-view depth buffers for the entire mission.
                    eyes.gallery[-1] = (SimpleNamespace(rgb=frame.rgb), eyes.gallery[-1][1])
                return frame

            eyes.observe = capture
            try:
                result = task.run()
            finally:
                eyes.observe = observe
                robot.monitor = monitor
                eyes.camera.close()
            result.update(control_sha256=control, fault_injected=miss)
            events = result["observations"]
            require(len(hashes) == len(events) == result["views"], "Missing captures")
            for key in META:
                put(out, key, [e[key] for e in events])
            put(out, "order", order)
            put(out, "seed", [seed])
        require(
            result["success"] and result["physics"]["success"],
            "Independent delivery failed: "
            + str(result.get("reason") or result["physics"].get("reason")),
        )
        # Build the witness sheet from the live camera arrays, prior to any NPZ
        # readback. Redirect only the CLI's sheet path into the staging folder.
        with patch.object(cli, "inside", lambda _: staging["sheet"]):
            cli.sheet(eyes.gallery, name)
        eyes.gallery.clear()
        require(len(imu) == len(robot.log) == len(task.poses), "Invalid motion clock")
        with ZipFile(staging["trace"], "x", compression=ZIP_DEFLATED, compresslevel=1) as out:
            for key in (*CLOCK, "stand_xy"):
                put(out, key, [entry[key] for entry in robot.log])
            put(out, "odom", task.poses)
            put(out, "imu_contacts", imu)
        data = dict(
            format=FORMAT,
            independent_capture=True,
            first_run_full_rgbd_available=False,
            record=result,
            hashes=hashes,
            sha256={k: digest(p) for k, p in staging.items() if k != "manifest"},
            original_sha256={k: digest(p) for k, p in original.items()},
        )
        write(staging["manifest"], data)
        # A manifest is the commit marker, written last. Never replace another
        # run, including a completed capture in a concurrent process.
        for key in ("frames", "trace", "sheet", "manifest"):
            require(not dest[key].exists(), f"Concurrent archive at {dest[key]}")
            staging[key].rename(dest[key])
        print(name, "stored", len(events), "lossless RGB-D exposures", flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name",
        choices=cli.PRESETS,
        action="append",
        help="Limit work to these presets. Can be repeated.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify", action="store_true", help="Never render, integrate or overwrite sensors"
    )
    group.add_argument(
        "--capture-only", action="store_true", help="Record missing archives and exit"
    )
    return parser.parse_args()


def main():
    args = arguments()
    guard()
    selected = list(dict.fromkeys(args.name or cli.PRESETS))
    control = signature()
    net = Detector()
    if not args.verify:
        inside(FOLDER).mkdir(exist_ok=True)
        for name in selected:
            collect(name, net, control)
            gc.collect()
    if not args.capture_only:
        verify(selected, net, control)


class Motion:
    """Replay the logged encoder, IMU and two foot-floor contact counts only.

    Odometry uses no other contact data. Rebuilding the two counted pairs
    lets us use its unmodified 50 Hz update, without integrating dynamics.
    """

    def __init__(self, m, initial, trace):
        self.odometry = Odometry(m, initial)
        self.trace = trace
        self.next = 0
        self.imu = SimpleNamespace()
        self.contact = SimpleNamespace()
        self.max_stance_delta = 0.0

    def sensor(self, k):
        i = 0 if k == self.odometry.sensors["imu_gyro"] else 3
        self.imu.data = self.packet[i : i + 3]
        return self.imu

    def advance(self, last):
        od = self.odometry
        while self.next <= last:
            i = self.next
            self.time = float(self.trace["time"][i])
            self.qpos = self.trace["qpos"][i]
            self.qvel = self.trace["qvel"][i]
            self.packet = self.trace["imu_contacts"][i]
            feet = np.repeat(od.feet, self.packet[6:].astype(int))
            self.contact.geom = np.column_stack((np.full_like(feet, od.floor), feet))
            od.update(self)
            self.max_stance_delta = max(
                self.max_stance_delta, float(np.max(abs(self.trace["odom"][i] - od.stance)))
            )
            self.next += 1


class Readback:
    """One lossless input per observe() call. Neither regenerate noise nor render."""

    def __init__(self, m, trace, data, archive):
        self.m, self.archive, self.trace = m, archive, trace
        self.info = data["record"]
        self.events = self.info["observations"]
        self.hashes = data["hashes"]
        self.n = 0
        self.motion = Motion(m, self.info["initial_stance"], trace)
        self.grid = OnlineMap()
        self.traffic = Traffic()
        self.map_views = 0
        self.plans = []
        self.slots = []
        self.placements = []
        self.errors = []
        require(len(self.events) == len(self.hashes), "Frame count mismatch")
        require(
            archive["order"].tolist() == self.info["order"]
            and archive["seed"].tolist() == [self.info["seed"]],
            "Sensor identity mismatch",
        )
        require(
            len(archive.files) == 3 * len(self.events) + len(META) + 2, "Incomplete sensor file"
        )
        for k in META:
            require(
                archive[k].tolist() == [e[k] for e in self.events], "Sensor metadata mismatch " + k
            )

    def check(self, ok, what):
        if not ok:
            self.errors.append(dict(index=self.n - 1, field=what))

    def capture(self, d, name):
        # Cameras.capture replacement. Use the ordinal even when clocks coincide.
        e = self.events[self.n]
        require(
            e is self.positions.event
            and name == e["camera"] + "_camera"
            and abs(e["t"] - d.time) < 1e-6,
            "Sensor index does not match exposure",
        )
        fields = {}
        for k in FIELDS:
            a = self.archive[f"{k}_{self.n:04d}"]
            require(array_hash(a) == self.hashes[self.n][k], f"Input changed at {self.n}: {k}")
            fields[k] = a
        require(
            fields["rgb"].shape == (540, 960, 3)
            and fields["rgb"].dtype == np.uint8
            and fields["depth"].shape == (540, 960)
            and fields["depth"].dtype == np.float32
            and fields["K"].shape == (3, 3)
            and fields["K"].dtype == np.float64,
            "Invalid RGB-D tensor",
        )
        return Frame(**fields, origin=None, rotation=None)

    def __call__(self, pixels, stage):
        # Impairment replacement. The archive already contains the actual inputs.
        require(self.events[self.n]["stage"] == stage, "Out-of-order frame")
        self.n += 1
        return pixels

    def close(self):
        pass

    def reframe(self, pixels, camera, d):
        e = self.positions.event
        i = replay.clock_index(self.trace["time"], e["t"])
        self.motion.advance(i)
        od = self.motion.odometry
        f = od.reframe(pixels, camera, self.motion)
        self.positions.frame = f
        self.check(
            f.origin.tolist() == e["origin"] and f.rotation.tolist() == e["rotation"],
            "estimated_camera_pose",
        )
        if "desks" in e:
            desks, bot = self.grid.update(f, od.stance[:2], d.time)
            self.map_views += 1
            self.check(desks == e["desks"], "desks_including_quality")
            self.check((None if bot is None else bot.tolist()) == e["cart"], "cart")
            if e["stage"] == "traffic":
                self.traffic.fit(self.grid.track, d.time)
            if e["stage"] == "place_scan":
                self.receiving_slot(e, f, desks)
        return f

    def receiving_slot(self, e, f, desks):
        leg = self.info["legs"][e["cycle"]]
        reach = {"apple": 0.382, "cup": 0.400}.get(leg["target"], 0.42)
        inset = reach - 0.31
        pose = next(k["pose"] for k in reversed(self.info["route"]) if k["end_s"] <= e["t"])
        for table in desks:
            b = table["desk"]
            if table["kind"] != "goal" or replay.distance(pose[:2], b[:2]) > 2.15:
                continue
            choices = []
            for u in free_slots(f, b, inset, table["yaw"]):
                p = corner(table, u - b[0], -0.5 * b[4] + inset)
                if all(replay.distance(p, old) >= 0.18 for old in self.placements):
                    choices.append(p)
            if not choices:
                continue
            self.placements.append(choices[0])
            self.slots.append(
                dict(index=self.n - 1, open_slots=len(choices), xy=choices[0].tolist())
            )
            self.check(
                table == leg["goal"]
                and len(choices) == leg["open_slots"]
                and choices[0].tolist() == leg["destination"][:2],
                "placement_choice",
            )
            break

    def detector(self, eyes, original, frame, desk):
        hits = original(frame, desk)
        e = self.positions.event
        if e["stage"] in ("survey", "search", "retry_search"):
            match = next((h for h in hits if h["label"] == e["target"]), None)
            if match is not None:
                leg = self.info["legs"][e["cycle"]]
                eyes.hit = match
                retry = e["stage"] == "retry_search"
                if retry:
                    attempt = next(
                        t
                        for t in reversed(leg["retries"])
                        if "old_station" in t and t["time_s"] <= e["t"]
                    )
                    plan = eyes.choose(self.m, hits, leg["side"], np.array(attempt["old_station"]))
                    self.check(
                        plan["station"] == attempt["new_station"] and plan["side"] == leg["side"],
                        "recovery_station",
                    )
                else:
                    plan = eyes.choose(self.m, hits)
                    self.check(
                        _canonical(plan) == _canonical(leg["plan"]) and match == leg["survey"],
                        "grasp_choice",
                    )
                self.plans.append(
                    dict(index=self.n - 1, side=plan["side"], station=plan["station"], retry=retry)
                )
        return hits

    def make_eyes(self, m, net, seed, positions):
        self.positions = positions
        eyes = Eyes(m, net, seed, self)
        # Cameras creates an idle executor. Close it before capture so a readback
        # never creates an OpenGL context, even on hosts with no video device.
        eyes.camera.close()
        eyes.camera = eyes.sensor = self
        detect = eyes.detect
        eyes.detect = lambda f, desk: self.detector(eyes, detect, f, desk)
        return eyes

    def finish(self):
        self.motion.advance(len(self.trace["time"]) - 1)
        self.check(self.motion.max_stance_delta == 0, "50Hz_estimated_stance")
        self.check(
            _canonical(self.motion.odometry.report()) == _canonical(self.info["odometry"]),
            "odometry_and_registration",
        )
        self.check(
            _canonical(self.traffic.history) == _canonical(self.info["traffic"]), "traffic_fits"
        )
        self.check(self.n == len(self.events), "all_frames_consumed")
        self.check(len(self.slots) == len(self.info["legs"]), "all_placements")
        attempts = sum(
            "new_station" in retry for leg in self.info["legs"] for retry in leg["retries"]
        )
        self.check(len(self.plans) == len(self.info["legs"]) + attempts, "all_grasps")
        return dict(
            ok=not self.errors,
            errors=self.errors,
            hash_verified_arrays=3 * self.n,
            odom_samples=self.motion.next,
            max_stance_delta=self.motion.max_stance_delta,
            map_views=self.map_views,
            traffic_fits=len(self.traffic.history),
            plans=self.plans,
            slots=self.slots,
        )


def compare_first(original, info, trace, control_sheet):
    """Full RGB-D from the first run never existed on disk. Compare only evidence retained."""
    ref = read_json(original["report"])
    changed = sorted(
        k
        for k in ref.keys() | info.keys()
        if k not in ref or k not in info or _canonical(ref[k]) != _canonical(info[k])
    )
    arrays = {}
    with np.load(original["trace"], allow_pickle=False) as old:
        for k in CLOCK:
            a, b = old[k], trace[k]
            same = a.shape == b.shape
            arrays[k] = dict(
                original_sha256=array_hash(a),
                replica_sha256=array_hash(b),
                original_shape=list(a.shape),
                replica_shape=list(b.shape),
                identical=same and a.dtype == b.dtype and array_hash(a) == array_hash(b),
                max_abs=float(np.max(abs(a - b))) if same else None,
            )
    with Image.open(original["sheet"]) as pic:
        reference = pic.convert("RGB")
        if reference.size == control_sheet.size:
            image = replay.rgb_difference(np.asarray(reference), np.asarray(control_sheet))
            image["identical"] = image["changed_pixels"] == 0
        else:
            image = dict(
                identical=False,
                original_size=list(reference.size),
                replica_size=list(control_sheet.size),
            )
    return dict(
        report_identical=not changed,
        changed_report_keys=changed,
        observations_identical=ref["observations"] == info["observations"],
        arrays=arrays,
        trace_identical=all(r["identical"] for r in arrays.values()),
        control_sheet=image,
        first_run_full_rgbd_comparable=False,
        all_retained_checks_match=not changed
        and image["identical"]
        and all(r["identical"] for r in arrays.values()),
    )


def verify_one(name, net, control):
    dest = files(name)
    original = originals(name)
    data = read_json(dest["manifest"])
    info = data["record"]
    hashes = {k: digest(p) for k, p in dest.items()}
    first_hashes = {k: digest(p) for k, p in original.items()}
    require(
        data["format"] == FORMAT and data["independent_capture"] is True,
        "Unexpected sensor provenance",
    )
    require(
        all(hashes[k] == data["sha256"][k] for k in ("frames", "trace", "sheet")),
        "Changed independent archive",
    )
    require(first_hashes == data["original_sha256"], "Original evidence has changed since capture")
    require(
        info["control_sha256"] == control
        and (info["seed"], info["order"], info["fault_injected"]) == cli.PRESETS[name],
        "Archived mission does not match the frozen preset",
    )
    with np.load(dest["trace"], allow_pickle=False) as packed:
        trace = {k: packed[k] for k in packed.files}
    length = len(trace["time"])
    require(
        length == round(info["duration_s"] * 50) + 1
        and np.max(abs(trace["time"] - np.arange(length) * 0.02)) < 1e-6
        and all(len(v) == length and np.isfinite(v).all() for v in trace.values()),
        "Incomplete independent 50 Hz trace",
    )
    with Image.open(dest["sheet"]) as image:
        sheet = image.convert("RGB")
    # Isolate the old-vs-new comparison. Never pass original-run observations
    # or pixels to readback. No dynamics integration or camera rendering here.
    m = model(info["seed"], info["order"])
    d = mj.MjData(m)
    with np.load(dest["frames"], allow_pickle=False) as packets:
        source = Readback(m, trace, data, packets)
        with patch.object(replay, "Eyes", source.make_eyes):
            samples = replay.exposures(m, d, trace, info, net, sheet)
        decisions = source.finish()
    result = replay.summary(samples)
    for record, stored in zip(samples, data["hashes"], strict=True):
        require(
            record["rgb_sha256"] == stored["rgb"] and record["depth_sha256"] == stored["depth"],
            "Observation changed on readback",
        )
        record["K_sha256"] = stored["K"]
    self_checks = dict(
        delivery=info["success"],
        physics=info["physics"]["success"],
        frame_count=len(samples) == len(data["hashes"]) == info["views"],
        perception=all(s["perception_ok"] for s in samples),
        decisions=decisions["ok"],
        exact_rgb_tiles=result["identical_thumbnails"] == result["thumbnails"] > 0,
        all_exposures=all(s["ok"] for s in samples),
    )
    self_ok = all(self_checks.values())
    first = compare_first(original, info, trace, sheet)
    return dict(
        seed=info["seed"],
        order=info["order"],
        fault_injected=info["fault_injected"],
        recorded_50hz=length,
        sha256=hashes,
        original_sha256=first_hashes,
        files={k: p.relative_to(ROOT).as_posix() for k, p in dest.items()},
        readback_ok=self_ok,
        readback_checks=self_checks,
        ok=self_ok and first["report_identical"] and first["trace_identical"],
        all_retained_checks_match=self_ok and first["all_retained_checks_match"],
        first_run_comparison=first,
        decisions=decisions,
        summary=result,
        samples=samples,
    )


def verify(selected, net, control):
    runs = {}
    for name in selected:
        print("Verifying independent archive", name, flush=True)
        run = verify_one(name, net, control)
        runs[name] = run
        print(
            name,
            "readback",
            run["readback_checks"],
            "first-run report changed fields",
            run["first_run_comparison"]["changed_report_keys"],
            "first-run 50Hz identical",
            run["first_run_comparison"]["trace_identical"],
            "first-run control RGB changed pixels",
            run["first_run_comparison"]["control_sheet"].get("changed_pixels"),
            flush=True,
        )
        gc.collect()
    prior = inside("outputs/reports/v4_replay.json")
    legacy = None
    if prior.is_file():
        result = read_json(prior)
        legacy = dict(sha256=digest(prior), ok=result["ok"], summary=result["summary"])
    ordered = [name for name in cli.PRESETS if name in runs]
    report = dict(
        independent_capture=True,
        first_run_full_rgbd_available=False,
        format=FORMAT,
        scope=ordered,
        complete=len(ordered) == len(cli.PRESETS),
        method=dict(
            provenance="Separate runs of the frozen scenarios. Not the unrecorded full RGB-D of the first runs.",
            capture="Unannotated RGB uint8, optical depth float32 in metres and K float64 at each observation, after impairment.",
            readback="Stored image arrays plus logged encoder, gyro, accelerometer and foot contacts. No rendering or integration. Forward kinematics for scoring and grasp checks.",
            ok="Lossless independent readback, exact replica control tiles, successful physics, identical first-run JSON data and 50 Hz time/qpos/qvel/ctrl.",
            all_retained_checks_match="Additionally requires identical first-run and replica control-sheet pixels. Prior independent re-render audit is preserved separately.",
        ),
        control_sha256=control,
        archive_code_sha256=digest("field/archive.py"),
        replay_code_sha256=digest("field/replay.py"),
        first_run_rerender=legacy,
        readback_ok=all(r["readback_ok"] for r in runs.values()),
        ok=all(r["ok"] for r in runs.values()),
        all_retained_checks_match=all(r["all_retained_checks_match"] for r in runs.values()),
        summary=replay.summary([s for name in ordered for s in runs[name]["samples"]]),
        runs={name: runs[name] for name in ordered},
    )
    output = OUTPUT if report["complete"] else f"{FOLDER}/v4_archive_{'_'.join(ordered)}.json"
    write(output, json.loads(_canonical(report)))
    print(
        output,
        "readback",
        report["readback_ok"],
        "report and 50Hz",
        report["ok"],
        "including first-run RGB",
        report["all_retained_checks_match"],
        flush=True,
    )
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
