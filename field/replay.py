"""Offline V4 exposure and support audit. Run from the project root.

    source ./runtime.env
    python -m field.replay

Inputs are the three v4_{demo,variants,recovery} JSON/NPZ/control PNG sets.
The only report written is outputs/reports/v4_replay.json. The archived pose
estimate is the input to perception. The independent reference is obtained by
MuJoCo forward kinematics, never passed to the detector or the wrist fitter.
The raw control images are not archived. Pixel comparisons therefore cover
the recorded RGB tiles, with separate hashes for every regenerated RGB-D pair.
"""

import gc
import hashlib
from dataclasses import replace

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from autonomy.mapping import Grid
from scripts.check_media import digest, read_json, require
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from vision.detector import NotFound
from vision.yolo import Detector, WEIGHTS
from .evaluation import signature
from .navigation import usable
from .objects import catalogue, family, model
from .perception import Eyes
from .planes import surfaces
from .rig import settings

RUNS = ("demo", "variants", "recovery")
OUTPUT = "outputs/reports/v4_replay.json"
TILES = ("explore", "survey", "before_close", "traffic", "place_scan", "after_release")


def distance(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def stats(values):
    v = np.asarray(list(values), dtype=float)
    if not v.size:
        return {"n": 0}
    return dict(
        n=len(v),
        mean=float(v.mean()),
        rms=float(np.mean(v**2) ** 0.5),
        p95=float(np.percentile(v, 95)),
        max=float(v.max()),
    )


def clock_index(times, t):
    i = round(t * 50)
    require(0 <= i < len(times) and abs(times[i] - t) < 1e-6, f"Missing 50 Hz sample at {t}")
    return i


def snapshot(m, d, trace, i):
    d.time = trace["time"][i]
    d.qpos[:] = trace["qpos"][i]
    d.qvel[:] = trace["qvel"][i]
    d.ctrl[:] = trace["ctrl"][i]
    d.qacc_warmstart[:] = 0
    mj.mj_forward(m, d)


def thumbnail_indices(events):
    # Reproduce Eyes.gallery's traffic de-duplication and cli.sheet's choice
    # of the first exploration / last other exposure in each cycle.
    slots, previous = {}, None
    for j, e in enumerate(events):
        key = e["cycle"], e["stage"]
        stage = e["stage"]
        if stage not in TILES and stage != "search":
            continue
        if stage == previous == "traffic":
            continue
        previous = stage
        if stage in TILES and (stage != "explore" or key not in slots):
            slots[key] = j
    order = sorted(slots, key=lambda k: (k[0], TILES.index(k[1])))
    return {slots[k]: i for i, k in enumerate(order)}


def thumbnail(sheet, index, rgb, event):
    tile = Image.fromarray(rgb)
    pen = ImageDraw.Draw(tile)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    for obj in event.get("objects", []):
        a, b, w, h = obj["box"]
        color = "#74ffd6" if obj["label"] == event["target"] else "#fbbc66"
        pen.rectangle((a, b, a + w, b + h), outline=color, width=2)
        pen.text(
            (a, max(0, b - 21)),
            obj["label"],
            fill=color,
            stroke_width=2,
            stroke_fill="black",
            font=font,
        )
    tile.thumbnail((416, 312))
    x, y = 424 * (index % 3) + 4, 352 * (index // 3) + 4
    original = sheet.crop((x, y, x + tile.width, y + tile.height))
    return dict(index=index, **rgb_difference(np.asarray(original), np.asarray(tile)))


def rgb_difference(reference, replay):
    """Preserve exact equality. Show the first differing RGB triplets for diagnosis."""
    diff = np.abs(replay.astype(np.int16) - reference)
    changed = diff.any(axis=2)
    examples = []
    for n in np.flatnonzero(changed)[:16]:
        y, x = divmod(int(n), replay.shape[1])
        examples.append(
            dict(x=x, y=y, reference=reference[y, x].tolist(), replay=replay[y, x].tolist())
        )
    return dict(
        pixels=changed.size,
        changed_pixels=int(changed.sum()),
        changed_channels=int(np.count_nonzero(diff)),
        mae=float(diff.mean()),
        max_abs=int(diff.max()),
        examples=examples,
    )


class ArchivedPose:
    """Use the logged estimate for the same exposure, including same-time retries."""

    def reframe(self, pixels, camera, d):
        e = self.event
        require(
            camera == e["camera"] + "_camera" and abs(d.time - e["t"]) < 1e-6,
            "Exposure order changed",
        )
        r = np.array(e["rotation"])
        require(
            np.allclose(r.T @ r, np.eye(3), atol=1e-9) and np.linalg.det(r) > 0,
            "Non-rotation in camera estimate",
        )
        self.frame = replace(pixels, origin=np.array(e["origin"]), rotation=r)
        return self.frame


def reference(m, d, frame, camera):
    c = m.camera(camera + "_camera").id
    R = d.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    return replace(frame, origin=d.cam_xpos[c].copy(), rotation=R)


def rotation_deg(a, b):
    delta = a.T @ b
    return float(
        np.rad2deg(np.arctan2(np.linalg.norm(delta - delta.T) / np.sqrt(2), np.trace(delta) - 1))
    )


def object_error(d, frame, truth, label, xyz, observed, source):
    point = d.body(family(label)).xpos
    return dict(
        label=label,
        source=source,
        xyz=list(map(float, xyz)),
        truth=point.tolist(),
        error_mm=1000 * distance(xyz, point),
        reprojection_px=distance(frame.project(xyz), truth.project(point)),
        replay_delta_mm=1000 * distance(xyz, observed) if observed is not None else None,
    )


def map_checks(grid, d, frame, event, row):
    desks = [s for s in surfaces(frame) if usable(s)]
    expected = [{k: v for k, v in desk.items() if k != "quality"} for desk in event["desks"]]
    # 'quality' is a navigation priority depending on the robot stance, not a plane fit.
    row["desks_match"] = desks == expected
    v, u = np.mgrid[: frame.depth.shape[0] : 4, : frame.depth.shape[1] : 4]
    p = frame.world(v.ravel(), u.ravel())
    cart = grid.courier(frame, p, v, u, d.time)
    row["cart_match"] = (None if cart is None else cart.tolist()) == event["cart"]
    if cart is not None:
        row["cart_mm"] = 1000 * distance(cart, d.body("courier").xpos[:2])
    return desks


def detect(eyes, frame, event, leg, desks):
    stage = event["stage"]
    src = [p for p in desks if p["kind"] == "source"]
    if stage in ("explore", "frontier", "return_scan"):
        return [obj for table in src for obj in eyes.detect(frame, table)]
    if stage == "after_release":
        return eyes.detect(frame, leg["goal"])
    if stage != "reacquire":
        # A wide search can see more than one worktop. Associate only with
        # the inspected counter, using the measured source / visited centres.
        anchor = leg["source"]["desk"][:2]
        if stage == "survey":
            anchor = leg["visited"][eyes.visit]
            eyes.visit += 1
        elif stage == "search":
            anchor = leg["visited"][eyes.visit - 1]
        table = min(src, key=lambda p: distance(p["desk"][:2], anchor), default=leg["source"])
        eyes.frames["A"] = table
    hits = eyes.detect(frame, eyes.frames["A"])
    target = next((h for h in hits if h["label"] == eyes.label), None)
    if target is not None:
        if stage != "reacquire":
            eyes.hit = target
        eyes.prior = np.array(target["xyz"])
    return hits


def wrist(eyes, d, event, leg, row):
    # Use the controller's recorded incoming command, never the wrist result
    # under test. A fresh same-time reacquisition takes precedence.
    stage = event["stage"]
    updates = leg["updates"]
    prior = eyes.prior
    if stage == "approach" and eyes.update_i < len(updates):
        u = updates[eyes.update_i]
        if abs(u["t"] - d.time) < 1e-6 and not eyes.fresh:
            prior = np.array(u["before"])
    try:
        xyz = eyes.wrist(d, leg["side"], prior, stage)
    except NotFound as err:
        row["no_fit"] = str(err)
        row["wrist_match"] = "xyz" not in event
        return None
    row["wrist_match"] = "xyz" in event and distance(xyz, event["xyz"]) < 1e-9
    if stage == "approach":
        u = updates[eyes.update_i]
        eyes.update_i += 1
        row["servo_match"] = bool(
            abs(u["t"] - d.time) < 1e-6
            and distance(xyz, u["measured"]) < 1e-9
            and distance(np.array(u["before"]) * 0.24 + 0.76 * xyz, u["command"]) < 1e-9
        )
        eyes.prior = np.array(u["command"])
    return xyz


def exposures(m, d, trace, info, net, sheet):
    positions = ArchivedPose()
    grid = Grid()
    events = info["observations"]
    tiles = thumbnail_indices(events)
    require(len(events) == info["views"] and tiles, "Incomplete exposure record")
    require(sheet.size == (1272, 352 * ((len(tiles) + 2) // 3)), "Control image dimensions")
    eyes = Eyes(m, net, info["seed"], positions)
    samples = []
    previous_rgb = None
    cycle = -1
    try:
        # The sensor consumes one independent noise sample per exposure.
        # Never group these by timestamp, even for identical camera poses.
        for j, e in enumerate(events):
            index = clock_index(trace["time"], e["t"])
            if j:
                require(index >= samples[-1]["frame"], "Out-of-order exposure")
            # Keep the same MuJoCo state, exactly as in Mission. A second exposure
            # still calls Eyes.observe and consumes a fresh sensor noise draw.
            same_state = bool(j and index == samples[-1]["frame"])
            if not same_state:
                snapshot(m, d, trace, index)
            positions.event = e
            leg = info["legs"][e["cycle"]]
            if cycle != e["cycle"]:
                if cycle >= 0:
                    require(
                        eyes.update_i == len(info["legs"][cycle]["updates"]),
                        "Missing wrist updates",
                    )
                cycle = eyes.cycle = e["cycle"]
                eyes.label, eyes.name = leg["label"], leg["target"]
                eyes.visit = eyes.update_i = 0
                eyes.prior = None
                eyes.fresh = False
            require(eyes.label == e["target"] == info["order"][cycle], "Wrong payload")
            row = dict(
                index=j,
                frame=index,
                t=e["t"],
                cycle=cycle,
                stage=e["stage"],
                camera=e["camera"],
                target=e["target"],
            )
            head = e["camera"] == "head"
            if head:
                eyes.observe(d, "head", e["stage"])
                xyz = None
            else:
                xyz = wrist(eyes, d, e, leg, row)
            f = positions.frame
            if same_state and j > 1 and e["camera"] == samples[-1]["camera"]:
                # The first exposure has an RGB shutter. Later ones change only
                # depth. This isolates RGB variation at an identical camera pose.
                row["same_pose_rgb"] = dict(previous=j - 1, **rgb_difference(previous_rgb, f.rgb))
            previous_rgb = f.rgb
            gt = reference(m, d, f, e["camera"])
            row.update(
                camera_mm=1000 * distance(f.origin, gt.origin),
                camera_deg=rotation_deg(f.rotation, gt.rotation),
                rgb_sha256=hashlib.sha256(f.rgb.tobytes()).hexdigest(),
                depth_sha256=hashlib.sha256(f.depth.tobytes()).hexdigest(),
            )
            desks = map_checks(grid, d, f, e, row) if "desks" in e else []
            if "objects" in e:
                hits = detect(eyes, f, e, leg, desks)
                row["detections_match"] = hits == e["objects"]
                row["objects"] = [
                    object_error(
                        d,
                        f,
                        gt,
                        h["label"],
                        h["xyz"],
                        e["objects"][i]["xyz"] if i < len(e["objects"]) else None,
                        h["source"],
                    )
                    for i, h in enumerate(hits)
                ]
            if xyz is not None:
                row["wrist"] = object_error(d, f, gt, e["target"], xyz, e.get("xyz"), "wrist")
            row["perception_ok"] = all(
                value for key, value in row.items() if key.endswith("_match")
            )
            if j in tiles:
                tile = thumbnail(sheet, tiles[j], f.rgb, eyes.events[-1])
                row["thumbnail"] = tile
                row["pixels_match"] = tile["changed_pixels"] == 0
            eyes.fresh = e["stage"] == "reacquire"
            row["ok"] = all(value for key, value in row.items() if key.endswith("_match"))
            samples.append(row)
        require(eyes.sensor.n == len(events), "Noise stream length")
        require(eyes.update_i == len(info["legs"][cycle]["updates"]), "Missing wrist updates")
    finally:
        eyes.camera.close()
    return samples


def support_window(m, d, trace, leg, end):
    """151 inclusive samples at 50 Hz. Solve contacts afresh at each saved state."""
    name = family(leg["label"])
    geom, table = m.geom(name + "_collision").id, m.geom("table_B").id
    joint = m.joint(name + "_free")
    iv, iq = int(joint.dofadr[0]), int(joint.qposadr[0])
    forces, tilts, extra = [], [], set()
    start = end - 150
    require(start >= 0, "Missing three-second stability interval")
    wrench = np.zeros(6)
    for i in range(start, end + 1):
        snapshot(m, d, trace, i)
        tilts.append(float(np.degrees(np.arccos(np.clip(d.body(name).xmat[8], -1, 1)))))
        load = 0.0
        for k, contact in enumerate(d.contact):
            a, b = map(int, contact.geom)
            if geom not in (a, b) or contact.efc_address < 0:
                continue
            other = b if a == geom else a
            mj.mj_contactForce(m, d, k, wrench)
            if other == table:
                load += float(wrench[0])
            elif wrench[0] > 1e-6:
                extra.add(m.geom(other).name or f"geom_{other}")
        forces.append(load)
    q = trace["qpos"][start : end + 1, iq : iq + 3]
    v = trace["qvel"][start : end + 1, iv : iv + 6]
    speed = float(np.max(np.linalg.norm(v[:, :3], axis=1)))
    angular = float(np.max(np.linalg.norm(v[:, 3:], axis=1)))
    error = np.linalg.norm(q - leg["destination"], axis=1)
    supported = sum(f > 0 for f in forces)
    passed = (
        supported == 151
        and not extra
        and max(tilts) < 10
        and speed < 0.005
        and angular < 0.08
        and max(error) < 0.03
    )
    return dict(
        ok=bool(passed),
        start_s=float(trace["time"][start]),
        end_s=float(trace["time"][end]),
        samples=len(q),
        supported_samples=supported,
        min_table_normal_N=min(forces),
        other_contacts=sorted(extra),
        max_tilt_deg=max(tilts),
        max_speed_mm_s=speed * 1000,
        max_angular_rad_s=angular,
        max_placement_mm=float(error.max() * 1000),
        placement_mm=float(error[-1] * 1000),
        xyz=q[-1].tolist(),
    )


def support(m, d, trace, leg):
    end = clock_index(trace["time"], leg["end_s"])
    final = len(trace["time"]) - 1
    at_release = support_window(m, d, trace, leg, end)
    at_end = at_release if end == final else support_window(m, d, trace, leg, final)
    start = int(m.joint(leg["target"] + "_free").qposadr[0])
    path = trace["qpos"][end:, start : start + 3]
    excursion = float(1000 * np.linalg.norm(path - path[0], axis=1).max())
    max_error = float(1000 * np.linalg.norm(path - leg["destination"], axis=1).max())
    delta = abs(at_release["placement_mm"] - leg["placement_mm"])
    return dict(
        label=leg["label"],
        body=leg["target"],
        destination=leg["destination"],
        delivered=at_release,
        final=at_end,
        placement_delta_mm=delta,
        max_drift_since_delivery_mm=excursion,
        max_placement_since_delivery_mm=max_error,
        ok=at_release["ok"] and at_end["ok"] and delta < 1e-6 and max_error < 30,
    )


def summary(samples):
    objects = [o for item in samples for o in item.get("objects", [])]
    wrists = [s["wrist"] for s in samples if "wrist" in s]
    images = [s["thumbnail"] for s in samples if "thumbnail" in s]
    repeats = [s["same_pose_rgb"] for s in samples if "same_pose_rgb" in s]
    return dict(
        exposures=len(samples),
        perception_matched=sum(s["perception_ok"] for s in samples),
        same_pose_rgb=dict(
            pairs=len(repeats),
            different_pairs=sum(t["changed_pixels"] > 0 for t in repeats),
            changed_pixels=sum(t["changed_pixels"] for t in repeats),
            max_abs=max((t["max_abs"] for t in repeats), default=0),
        ),
        identical_thumbnails=sum(t["changed_pixels"] == 0 for t in images),
        max_pixel_delta=max((t["max_abs"] for t in images), default=0),
        changed_channels=sum(t["changed_channels"] for t in images),
        same_time_pairs=sum(
            a["t"] == b["t"] and a["index"] + 1 == b["index"] for a, b in zip(samples, samples[1:])
        ),
        matched=sum(s["ok"] for s in samples),
        thumbnails=len(images),
        pixels_compared=sum(t["pixels"] for t in images),
        changed_pixels=sum(t["changed_pixels"] for t in images),
        camera_mm=stats(s["camera_mm"] for s in samples),
        camera_deg=stats(s["camera_deg"] for s in samples),
        head_mm=stats(o["error_mm"] for o in objects),
        grasp_survey_mm=stats(
            o["error_mm"]
            for s in samples
            if s["stage"] in ("survey", "search", "retry_search")
            for o in s.get("objects", [])
            if o["label"] == s["target"]
        ),
        before_close_mm=stats(
            s["wrist"]["error_mm"] for s in samples if s["stage"] == "before_close" and "wrist" in s
        ),
        after_release_mm=stats(
            o["error_mm"]
            for s in samples
            if s["stage"] == "after_release"
            for o in s.get("objects", [])
            if o["label"] == s["target"]
        ),
        wrist_mm=stats(o["error_mm"] for o in wrists),
        reprojection_px=stats(o["reprojection_px"] for o in objects + wrists),
        replay_delta_mm=stats(
            o["replay_delta_mm"] for o in objects + wrists if o["replay_delta_mm"] is not None
        ),
        cart_mm=stats(s["cart_mm"] for s in samples if "cart_mm" in s),
        per_camera={
            name: dict(
                translation_mm=stats(s["camera_mm"] for s in samples if s["camera"] == name),
                rotation_deg=stats(s["camera_deg"] for s in samples if s["camera"] == name),
            )
            for name in sorted(set(s["camera"] for s in samples))
        },
    )


def audit(name, net, control):
    stem = "v4_" + name
    files = dict(
        trace=f"outputs/traces/{stem}.npz",
        report=f"outputs/reports/{stem}.json",
        sheet=f"outputs/images/{stem}_control.png",
    )
    hashes = {k: digest(path) for k, path in files.items()}
    info = read_json(files["report"])
    seed, order = info["seed"], info["order"]
    require(info["settings"] == settings(seed), "Incorrect sensor configuration")
    require(
        [r["label"] for r in info["legs"]] == order
        and [r["target"] for r in info["legs"]] == list(catalogue(order)),
        "Payload labels do not match free bodies",
    )
    with np.load(inside(files["trace"]), allow_pickle=False) as z:
        require(int(z["seed"]) == seed and int(z["fps"]) == 50, "Wrong trace")
        trace = {key: z[key] for key in ("time", "qpos", "qvel", "ctrl", "stand_xy", "odom")}
    times = trace["time"]
    require(
        len(times) == round(info["duration_s"] * 50) + 1
        and np.max(abs(times - np.arange(len(times)) * 0.02)) < 1e-6
        and all(len(v) == len(times) and np.isfinite(v).all() for v in trace.values()),
        "Incomplete trace or irregular sampling",
    )
    xy = 1000 * np.linalg.norm(trace["stand_xy"] - trace["odom"][:, :2], axis=1)
    stance = stats(xy)
    m = model(seed, order)
    for group, geoms in (
        ("floor", ["floor"]),
        ("table", ["table_A", "table_B", "table_C"]),
        ("pad", [s + "_pad_" + i for s in ("left", "right") for i in ("1", "2")]),
    ):
        for geom in geoms:
            m.geom(geom).friction[0] = info["friction"][group]
    d = mj.MjData(m)
    with Image.open(inside(files["sheet"])) as picture:
        samples = exposures(m, d, trace, info, net, picture.convert("RGB"))
    payloads = [support(m, d, trace, leg) for leg in info["legs"]]
    checks = dict(
        successful_delivery=info["success"] and info["completed"] == len(order),
        signature=info["control_sha256"] == control,
        inputs_unchanged=hashes == {k: digest(v) for k, v in files.items()},
        odometry_metrics=abs(stance["rms"] - info["localization_rms_mm"]) < 1e-6
        and abs(stance["max"] - info["localization_max_mm"]) < 1e-6,
        views=all(r["ok"] for r in samples),
        perception=all(r["perception_ok"] for r in samples),
        exact_rgb_tiles=all(r.get("pixels_match", True) for r in samples),
        support=all(p["ok"] for p in payloads),
        measurements=all(
            any(s["cycle"] == k and "wrist" in s and s["stage"] == "before_close" for s in samples)
            and any(
                s["cycle"] == k
                and s["stage"] == "after_release"
                and any(o["label"] == label for o in s["objects"])
                for s in samples
            )
            for k, label in enumerate(order)
        ),
    )
    return dict(
        ok=all(checks.values()),
        checks=checks,
        seed=seed,
        order=order,
        sha256=hashes,
        control_sha256=info["control_sha256"],
        summary=summary(samples),
        stance_mm=stance,
        payloads=payloads,
        samples=samples,
    )


def main():
    guard()
    control = signature()
    net = Detector()
    runs = {}
    for name in RUNS:
        print("Replaying", name, flush=True)
        try:
            result = audit(name, net, control)
            print(name, result["checks"], result["summary"]["exposures"], "exposures", flush=True)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            result = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
        runs[name] = result
        gc.collect()
    passed = all(r["ok"] for r in runs.values())
    report = dict(
        ok=passed,
        control_sha256=control,
        weights_sha256=digest(WEIGHTS),
        replay_sha256=digest("field/replay.py"),
        mujoco=mj.__version__,
        method=dict(
            pose="Archived camera estimates vs MuJoCo forward kinematics",
            images="Exact comparisons on stored annotated RGB tiles only. Full RGB-D hashes are regenerated.",
            repeated_rgb="Consecutive post-shutter same-state camera exposures, previous RGB vs next RGB. Diagnostic only.",
            head="All detected instances, including non-targets",
            reprojection="Estimated centre in estimated camera vs actual body centre in actual camera",
            support="3 s at each delivery and at the end, sampled at 50 Hz, table_B only",
        ),
        summary=summary([s for run in runs.values() for s in run.get("samples", [])]),
        runs=runs,
    )
    write(OUTPUT, report)
    print(OUTPUT, "PASS" if passed else "FAIL")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
