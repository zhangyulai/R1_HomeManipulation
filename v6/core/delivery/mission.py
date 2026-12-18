"""Fresh robot reset and continuous RGB-D delivery after a first-visit survey."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import cv2
import mujoco as mj
from field import scene as env
from field.rig import settings
from v51 import world, survey
from v52 import mission as previous
from v53 import timing, benchmark
from scripts.check_media import require, digest
from scripts.safety import inside
from tasks.tabletop_cli import write
from .homes import setup, path, directory
from .survey import memory


@contextmanager
def oscillator(phase):
    # Only the passive environmental rail is initialized here. Its evolution
    # after reset remains a damped physical oscillator at the native timestep.
    def initialize(m, d, seed, moving=False):
        require(d.time == 0 and not moving, "environment reset outside startup")
        d.joint("sweep").qpos[0] = 1.2 * np.sin(phase)
        d.joint("sweep").qvel[0] = (
            1.2 * np.sqrt(0.21 / 6) * settings(seed)["speed_scale"] * np.cos(phase)
        )
        mj.mj_forward(m, d)

    with patch.object(env, "initialize", initialize):
        yield


def contacts(t, c):
    """Extra read-only 500 Hz check, independent of which contact ended a trial."""
    m = t.m
    root = m.body_rootid[m.geom_bodyid]
    robot = root == m.body("pelvis").id
    guest = np.array([m.body(i).name.startswith("guest_part_") for i in m.geom_bodyid])
    pairs = robot[:, None] & guest[None, :]
    pairs = pairs | pairs.T
    require(bool(pairs.any()) == (c["kind"] == "visitor"), "unexpected guest rig")
    events = dict(samples=0, contact_steps=0, first_s=None)
    previous = t.audit.previous if t.audit else t.r.observer

    def audit(m, d):
        previous(m, d)
        events["samples"] += 1
        if c["kind"] == "visitor" and d.ncon:
            a, b = d.contact.geom.T
            if pairs[a, b].any():
                if events["first_s"] is None:
                    events["first_s"] = float(d.time)
                events["contact_steps"] += 1

    if t.audit:
        t.audit.previous = audit
    else:
        t.r.observer = audit
    return events


def build(h, c, net, archive=False, verbose=False, update=None):
    cv2.setRNGSeed(c["key"])
    require(c["seed"] == h["seed"], "wrong apartment")
    ref = memory(c["map"], h)
    with oscillator(c["phase"]), setup(h), patch.object(
        previous, "reference", lambda seed: ref
    ):
        t = timing.build(c, net, verbose, archive, archive)
    if update:
        require(
            update["atlas_sha256"] == ref[1]["map_sha256"]["atlas.npz"],
            "session mismatch",
        )
        t.saved = update
    counter = contacts(t, c)
    t.s.limits.update(EXPLORE=530.0, NAV_GOAL=315.0, YIELD=180.0)
    return t, counter


def assess(r, h):
    with patch.object(world, "REFERENCE", np.array(h["pose"])):
        reason = benchmark.score(r)
    audit = r["person_audit"]
    if audit["samples"] != r["steps"] or audit["contact_steps"]:
        return "pedestrian contact or incomplete physics monitor"
    return reason


def run(h, c, net, record=None, verbose=False, update=None):
    t, contact = build(h, c, net, bool(record), verbose, update)
    with setup(h):
        if record:
            from .capture import capture

            row = capture(t, record)
        else:
            row = t.run()
    r = survey.clean(row)
    r.update(
        person_audit=contact,
        home=h,
        key=c["key"],
        mode="revisit",
        physical_success=r["success"],
        physical_reason=r["reason"],
    )
    r["reason"] = assess(r, h)
    r["success"] = r["reason"] is None
    if record:
        folder = directory(record)
        t.nav.memory.save(folder, t.nav.grid, t.odom)
        r["map_sha256"] = {
            p: digest(folder / p) for p in ("map.npz", "slam.npz", "places.json")
        }
        write(path(record), survey.clean(r))
    return survey.clean(r)
