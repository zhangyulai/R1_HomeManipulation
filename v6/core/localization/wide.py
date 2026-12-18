"""Predeclared wide-area RGB-D relocalization test. Run python -m v51.wide.

Each exposure is a MuJoCo reset to a prescribed standing pose, with the yaw
axis through the same foot centre. This is a controlled acquisition test, not
a dynamic turn or a navigation benchmark. The matcher sees only a historical
atlas, RGB-D, intrinsics and the rig FK computed in the zero-start frame.
"""

from collections import Counter
from hashlib import sha256
import gc
import json
import cv2
import mujoco as mj
import numpy as np

from controllers.arm_ik import Arm
from controllers.locomotion import rot
from field import scene
from field.rig import Impairment
from scripts.check_media import digest, require
from scripts.safety import guard, inside
from simulation.house import config
from simulation.tabletop import SPECS
from tasks.tabletop_cli import write
from v5.test_rooms import footprint
from vision.camera import Cameras
from vision.detector import Frame
from . import rooms, world
from .matcher import Atlas, Matcher

PLAN = "outputs/reports/v51_wide_plan.json"
OUTPUT = "outputs/reports/v51_wide.json"
SPACING = 0.04
RADIUS = 0.50
RANDOM = 51427439
N = 10
CONF = 0.31
# Two staggered rotations, with slightly different head pitches. Stop at
# the first multi-view fix. No hypothesis is ever selected by pose error.
SCAN = [
    (float(a * np.pi / 3), pitch)
    for pitch, offset in [(0.085, 0.0), (-0.095, 0.5)]
    for a in np.arange(6) + offset
]


def atlas_path(seed):
    return inside(f"outputs/maps/v51_{seed}/atlas.npz")


def read(path):
    return json.loads(inside(path).read_text())


def array_hash(*arrays):
    sh = sha256()
    for arr in arrays:
        sh.update(np.ascontiguousarray(arr).tobytes())
    return sh.hexdigest()


def sample_plan(seed):
    """Uniform sample without replacement on a physical 40 mm clearance grid."""
    m = rooms.model(seed, ["can"])
    distance, _ = footprint(m)
    house = config()
    x, y = (
        np.arange(house[key][0] + SPACING * 0.5, house[key][1], SPACING)
        for key in ("x_limits", "y_limits")
    )
    xy = np.stack(np.meshgrid(x, y), axis=-1)
    dist = distance(xy.reshape(-1, 2)).reshape(len(y), len(x))
    reference = np.asarray(world.REFERENCE)
    away = np.linalg.norm(xy - reference[:2], axis=2)
    ref = np.unravel_index(away.argmin(), away.shape)
    _, labels = cv2.connectedComponents((dist >= RADIUS).astype("uint8"), connectivity=4)
    require(labels[ref] != 0, "reference outside free component")
    connected = labels == labels[ref]
    # The cart can travel 1.20 m on either side of its centre. Remove the
    # swept capsule from starting sites, without disconnecting either side.
    rail = scene.environment(seed)["rail"]
    gap = np.hypot(xy[:, :, 0] - np.clip(xy[:, :, 0], -1.52, 0.88), xy[:, :, 1] - rail) - 0.192
    eligible = connected & (gap >= RADIUS) & (away >= 0.64)
    rng = np.random.default_rng(RANDOM + seed)
    chosen = rng.choice(np.flatnonzero(eligible), size=N, replace=False)
    views = []
    for j, flat in enumerate(chosen):
        cell = np.unravel_index(flat, eligible.shape)
        views.append(
            dict(
                id=seed * 100 + j,
                start=[*map(float, xy[cell]), float(rng.uniform(-np.pi, np.pi))],
                noise_seed=RANDOM + seed * 100 + j,
                static_clearance_m=float(dist[cell]),
                rail_gap_m=float(gap[cell]),
                offset_m=float(away[cell]),
            )
        )
    report = read(f"outputs/reports/v51_map_{seed}.json")
    original = digest(atlas_path(seed))
    require(
        report["success"] and report["map_sha256"]["atlas.npz"] == original,
        "atlas differs from frozen reference",
    )
    require(np.allclose(report["apartment_start"], reference), "reference pose changed")
    return dict(
        seed=seed,
        layout=rooms.layout_name(seed),
        eligible_count=int(eligible.sum()),
        eligible_area_m2=float(eligible.sum() * SPACING**2),
        mask_sha256=array_hash(eligible),
        atlas_sha256=original,
        starts=views,
    )


def frozen():
    if not inside(PLAN).exists():
        plans = []
        for seed in world.SCENES:
            plans.append(sample_plan(seed))
            print("plan", seed, plans[-1]["eligible_count"], flush=True)
            gc.collect()
        # Write the complete set before the first matcher is instantiated.
        write(
            PLAN,
            dict(
                random_seed=RANDOM,
                reference=world.REFERENCE.tolist(),
                spacing_m=SPACING,
                static_radius_m=RADIUS,
                min_rail_clearance_m=RADIUS,
                min_offset_m=0.64,
                sampling="Uniform without replacement over centres of 4-connected free floor cells from the reference. Static clearance >=0.50 m. Then exclude the cart swept envelope plus 0.50 m, and the 0.64 m reference disk. Independent uniform yaw in [-pi,pi).",
                acceptance=dict(confidence=CONF, min_inlier_views=2, xy_mm=50.0, yaw_deg=3.0),
                scan_yaw_pitch_rad=SCAN,
                apartments=plans,
            ),
        )
    plan = read(PLAN)
    require(
        len(plan["apartments"]) == 10 and sum(len(p["starts"]) for p in plan["apartments"]) == 100,
        "bad plan size",
    )
    require(np.allclose(plan["scan_yaw_pitch_rad"], SCAN), "scan changed")
    return plan


def canonical(m):
    """Camera FK for the commanded local poses only. No start or renderer data."""
    arm = Arm(m)
    k = m.camera("head_camera").id
    body = m.cam_bodyid[k]
    mount = np.empty(9)
    mj.mju_quat2Mat(mount, m.cam_quat[k])
    mount = mount.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    fk = mj.MjData(m)
    commands = []
    for yaw, pitch in SCAN:
        q = arm.stand(np.array([0.0, 0.0, yaw]))
        q[35] = pitch
        fk.qpos[:] = q
        mj.mj_kinematics(m, fk)
        R = fk.xmat[body].reshape(3, 3)
        eye = fk.xpos[body] + R @ m.cam_pos[k]
        commands.append((q, eye, R @ mount))
    return commands


def acquire(m, d, camera, commands, seed, entry, noise):
    # This is the simulator side of the interface. Discard rendered extrinsics
    # and use an independently derived local camera transform for the matcher.
    start = np.asarray(entry["start"])
    root = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    floor = m.geom("floor").id
    props = scene.episode(seed, "can")[1]
    for (yaw, _), (q, eye, basis) in zip(SCAN, commands, strict=True):
        mj.mj_resetData(m, d)
        d.qpos[:] = q
        d.qpos[:2] = rot(start[2]) @ q[:2] + start[:2]
        angle = 0.5 * (start[2] + yaw)
        d.qpos[3:7] = [np.cos(angle), 0.0, 0.0, np.sin(angle)]
        for name, (x, y, theta) in props.items():
            d.joint(name + "_free").qpos[:] = [
                x,
                y,
                0.74005 + SPECS[name][1] / 2,
                np.cos(theta / 2),
                0.0,
                0.0,
                np.sin(theta / 2),
            ]
        mj.mj_forward(m, d)
        if any(root[i] != root[j] and floor not in (i, j) for i, j in d.contact.geom):
            yield None
            return
        raw = camera.capture(d, "head_camera")
        yield noise(Frame(raw.rgb, raw.depth, raw.K, eye, basis), "relocalize")


def register(matcher, stream):
    """Blind policy. No apartment pose, seed, oracle or ground truth input."""
    matcher.history.clear()
    attempts = []
    for f in stream:
        if f is None:
            return None, attempts, "nonfloor_contact"
        candidate = matcher.observe(f)
        attempts.append(
            dict(
                exposure_sha256=array_hash(f.rgb, f.depth, f.K),
                local_mount_sha256=array_hash(f.origin, f.rotation),
                candidate=candidate,
            )
        )
        if candidate and candidate["views"] >= 2 and candidate["confidence"] >= CONF:
            return candidate, attempts, None
    return None, attempts, "unconfirmed"


def assess(entry, fit, attempts, reason):
    error = world.score_pose(world.REFERENCE, np.asarray(entry["start"]), fit)
    if error and (error["xy_mm"] > 50 or error["yaw_deg"] > 3):
        reason = "wrong_pose"
    return dict(
        **entry,
        match=fit,
        pose_error=error,
        success=reason is None,
        reason=reason,
        views=len(attempts),
        attempts=attempts,
    )


def evaluate(plan):
    seed = plan["seed"]
    require(digest(atlas_path(seed)) == plan["atlas_sha256"], "frozen atlas changed")
    cv2.setRNGSeed(RANDOM + seed)
    matcher = Matcher(Atlas.load(atlas_path(seed)))
    m = rooms.model(seed, ["can"])
    d = mj.MjData(m)
    commands = canonical(m)
    rows = []
    with Cameras(m) as camera:
        for entry in plan["starts"]:
            noise = Impairment(entry["noise_seed"])
            stream = acquire(m, d, camera, commands, seed, entry, noise)
            fit, attempts, reason = register(matcher, stream)
            stream.close()
            row = assess(entry, fit, attempts, reason)
            row.update(
                seed=seed, sigma_mm=noise.config["sigma_mm"], occlusion=noise.config["occlusion"]
            )
            rows.append(row)
            print(row["id"], row["views"], row["reason"] or "OK", row["pose_error"], flush=True)
    return rows


def summary(rows):
    n = len(rows)
    hits = sum(r["success"] for r in rows)
    ok = [r["pose_error"] for r in rows if r["success"]]
    agg = {}
    for key in ("xy_mm", "yaw_deg"):
        if ok:
            agg[key] = dict(
                zip(
                    ("median", "p95", "max"),
                    np.percentile([q[key] for q in ok], [50, 95, 100]).tolist(),
                )
            )
    return dict(
        total=n,
        successful=hits,
        success_rate=hits / n if n else None,
        failures=dict(Counter(r["reason"] for r in rows if not r["success"])),
        successful_errors=agg,
        exposures=sum(r["views"] for r in rows),
        offset_range_m=[min(r["offset_m"] for r in rows), max(r["offset_m"] for r in rows)],
    )


def main():
    guard()
    cv2.setNumThreads(1)
    plan = frozen()
    paths = [
        "v51/wide.py",
        "v51/rooms.py",
        "v51/matcher.py",
        "v51/world.py",
        "v5/test_rooms.py",
        "v5/rooms.py",
        "field/rig.py",
        "controllers/arm_ik.py",
        "vision/camera.py",
    ]
    signature = {p: digest(p) for p in paths}
    metadata = dict(
        plan_sha256=digest(PLAN),
        code_sha256=signature,
        command="source ./runtime.env && python -m v51.wide",
        protocol="Controlled resets to kinematic double-support poses, no walking or dynamics. One room model and one frozen descriptor index cached per apartment. Head camera 960x540 with first-frame occlusion and depth noise. Local camera FK from canonical zero-stance commands, not actual world pose. Confidence >=0.31 with inliers in at least two exposures, XY <=50 mm and wrapped yaw <=3 deg. No ground-truth candidate selection.",
        versions=dict(mujoco=mj.__version__, numpy=np.__version__, opencv=cv2.__version__),
    )
    rows = []
    if inside(OUTPUT).exists():
        old = read(OUTPUT)
        require(
            old["plan_sha256"] == metadata["plan_sha256"] and old["code_sha256"] == signature,
            "previous result differs; preserving it",
        )
        rows = old["trials"]
    for group in plan["apartments"]:
        seed = group["seed"]
        require(digest(atlas_path(seed)) == group["atlas_sha256"], "reference atlas changed")
        if any(r["seed"] == seed for r in rows):
            continue
        rows.extend(evaluate(group))
        gc.collect()
        groups = {
            str(s): summary([r for r in rows if r["seed"] == s])
            for s in sorted(set(r["seed"] for r in rows))
        }
        write(
            OUTPUT,
            dict(
                **metadata,
                complete=len(rows) == 100,
                summary=summary(rows),
                apartments=groups,
                trials=rows,
            ),
        )
    print(summary(rows), flush=True)


if __name__ == "__main__":
    main()
