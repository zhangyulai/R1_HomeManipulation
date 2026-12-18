"""Side approaches around the measured rail end and sensor-aligned self returns."""

import numpy as np
import mujoco as mj
from scipy.spatial import cKDTree
from tasks.state_machine import Fault
from v5.navigation import norm, bearing
from whole_table.motion import angle


def coplanar_echo(task):
    """Recognize the wrist camera housing with calibrated rays and encoder FK.

    The pre-existing sweep filters contact boxes. Non-colliding visual components
    (notably the wrist optics) can protrude beyond them. Do not reject returns
    by color, height or proximity alone. No other scene bodies enter the test.
    """
    nav, odo = task.nav, task.odom
    sweep, model = nav.sweep, task.m
    observe = sweep.observe
    shapes = []
    for g, b in enumerate(model.geom_bodyid):
        if (
            model.body_rootid[b] != model.body("pelvis").id
            or model.geom_group[g] >= 3
            or model.geom_rgba[g, 3] <= 0
            or not any(k in model.body(b).name for k in ("wrist", "Dex1", "finger"))
        ):
            continue
        R = np.empty(9)
        mj.mju_quat2Mat(R, model.geom_quat[g])
        shapes.append((g, b, R.reshape(3, 3)))

    def refine(frame, base):
        observe(frame, base)
        if (
            task.r.carrying
            or task.r.phase != "EXPLORE"
            or sweep.near is None
            or not len(sweep.cloud)
            or odo.map.lost
        ):
            return
        candidates = np.flatnonzero(
            np.linalg.norm(sweep.cloud[:, :2] - base[:2], axis=1) < 0.39
        )
        if not len(candidates):
            return
        xyz = sweep.cloud[candidates]
        residual = np.full(len(candidates), np.inf)
        origin = np.ascontiguousarray(frame.origin, dtype=float)
        rays = xyz - origin
        lengths = np.linalg.norm(rays, axis=1)
        # Use a private FK scratch buffer for ray/mesh intersection.
        probe = sweep.probe
        for g, b, R in shapes:
            basis = odo.rotation @ odo.fk.xmat[b].reshape(3, 3)
            center = (
                odo.position + odo.rotation @ odo.fk.xpos[b] + basis @ model.geom_pos[g]
            )
            axes = basis @ R
            box = model.geom_aabb[g]
            local = (xyz - center) @ axes
            near = np.flatnonzero(
                np.all(np.abs(local - box[:3]) < box[3:] + 0.008, axis=1)
            )
            if not len(near):
                continue
            kind = model.geom_type[g]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                probe.geom_xpos[g] = center
                probe.geom_xmat[g] = axes.ravel()
            for j in near:
                ray = rays[j] / lengths[j]
                if kind == mj.mjtGeom.mjGEOM_MESH:
                    d = mj.mj_rayMesh(model, probe, g, origin, ray)
                else:
                    d = mj.mju_rayGeom(
                        center, axes.ravel(), model.geom_size[g], origin, ray, kind
                    )
                if d > 0:
                    residual[j] = min(residual[j], abs(d - lengths[j]))
        own = residual <= 0.006
        if own.any():
            nav.recovery.append(
                dict(
                    action="wrist_housing_echo",
                    t=float(task.r.d.time),
                    tested=len(candidates),
                    matches=int(own.sum()),
                    max_error_mm=float(1000 * residual[own].max()),
                )
            )
            sweep.cloud = np.delete(sweep.cloud, candidates[own], axis=0)
            sweep.tree = cKDTree(sweep.cloud) if len(sweep.cloud) else None

    sweep.observe = refine


def around(task):
    transfer = task.transfer
    nav, w = task.nav, task.walker
    grid = nav.grid

    def staging(goal, side, line):
        a = w.at.copy()
        current = float(a[:2] @ side - line)
        axis = np.asarray(task.band["normal"])
        tangent = np.array([axis[1], -axis[0]])
        lo, hi = task.band["span"]
        lateral = float(a[:2] @ tangent)
        outside = max(lateral - hi, lo - lateral)
        if current >= 0.48 or outside <= 0.79 or task.r.carrying:
            return transfer(goal, side, line)

        end, sign = (hi, 1.0) if lateral > hi else (lo, -1.0)

        def metrics(start, stop):
            xy = np.linspace(start, stop, 72)
            u = xy @ tangent
            rail = np.hypot(xy @ side - line, np.maximum(0, np.maximum(lo - u, u - hi)))
            gaps = grid.clearance(xy)
            return float(min(gaps)), float(gaps[-1]), float(min(rail))

        def safe(values):
            path_gap, arrival, rail = values
            return path_gap >= 0.40 and arrival >= 0.455 and rail >= 0.715

        # Stand clear of the end, round the corner in the visible aisle,
        # then rejoin the ordinary half-plane transfer. No apartment axes.
        choices = []
        for gap in (0.50, 0.53, 0.56):
            for lateral_shift in (0.0, 0.07, -0.06, 0.14):
                first = (line + gap) * side + (lateral + lateral_shift * sign) * tangent
                c1 = metrics(a[:2], first)
                if not safe(c1) or c1[1] < 0.49:
                    continue
                for edge in (0.54, 0.58, 0.62, 0.49):
                    for depth in (0.52, 0.54, 0.56, 0.58):
                        mid = (line + depth) * side + (end + edge * sign) * tangent
                        c2 = metrics(first, mid)
                        if not safe(c2):
                            continue
                        for reach in (0.76, 0.79, 0.82):
                            last = (line + reach) * side + (end + 0.09 * sign) * tangent
                            c3 = metrics(mid, last)
                            if not safe(c3):
                                continue
                            cost = (
                                min(c1[0], c2[0], c3[0])
                                + 0.18 * min(c1[1], c2[1], c3[1])
                                - 0.15 * abs(lateral_shift)
                                - 0.15 * abs(reach - 0.76)
                            )
                            choices.append((cost, [first, mid, last]))
        if not choices:
            raise Fault("no clear measured route around traffic endpoint")
        path = max(choices, key=lambda item: item[0])[1]
        rec = dict(
            action="round_rail_end",
            t=float(task.r.d.time),
            entered=current,
            lateral_gap=outside,
            waypoints=[p.tolist() for p in path],
            moves=[],
        )
        nav.recovery.append(rec)
        for k, point in enumerate(path):
            at = w.at.copy()
            yaw = bearing(point - at[:2])
            if abs(angle(yaw - at[2])) > 0.025:
                if not nav.sweep.transit(at, np.r_[at[:2], yaw]):
                    raise Fault("occluded turn near rail end")
                nav.turn(yaw)
                task.scan("staging")
            values = metrics(w.at[:2], point)
            if not safe(values):
                raise Fault("rail end route changed after turn")
            chord = np.array([w.at[:2], point])
            item = nav.window(chord, yaw)
            if item is None or norm(item[1][:2] - point) > 0.001:
                raise Fault("rail end gait unavailable")
            nav.commit(chord, item)
            task.scan("staging")
            rec["moves"].append(
                dict(
                    t=float(task.r.d.time),
                    gap_m=values[0],
                    end_m=values[1],
                    rail_m=values[2],
                )
            )
        return transfer(goal, side, line)

    task.transfer = staging


def install(task):
    coplanar_echo(task)
    around(task)
