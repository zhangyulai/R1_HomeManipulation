"""Run the pre-registered twenty deliveries with a 500 Hz apple aperture ramp."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np

from scripts.check_media import digest, require
from scripts.safety import inside
from . import twenty
from .twenty import signature as original_signature
from .twenty_plan import paths as original_paths
from .unload_control import Profile, STEPS, DT

# The archive sweep identified a broad interval with four successful probes.
# The opening springs, not the force clamp, lead the release in this profile.
PROFILE = Profile(unload_s=0.44, open_at_s=0.0, fully_open_s=0.24, power=1.0)


def paths(label):
    report, trace = original_paths(label)
    if label == "plan":
        return report, trace
    return tuple(
        inside(p.with_name(p.name.replace("v54_twenty_", "v54_unload_")))
        for p in (report, trace)
    )


def signature():
    return dict(
        original_signature(),
        **{
            p: digest(p)
            for p in (
                "v54/unload_control.py",
                "v54/unload.py",
                "controllers/gripper.py",
                "configs/gripper.yaml",
                "controllers/locomotion.py",
                "simulation/tabletop.py",
            )
        }
    )


class Smooth(twenty.RoundTrips):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        robot = self.r
        grip = robot.grip
        standard_drive = grip.drive
        require(robot.m.opt.timestep == DT, "unexpected physical step")
        self.release_log = []
        tables = {robot.m.geom("table_" + s).id for s in "ABC"}

        def drive():
            if robot.phase != "RELEASE_CAN":
                return standard_drive()
            if not self.release_log or self.release_log[-1]["cycle"] != robot.cycle:
                self.release_log.append(
                    dict(
                        cycle=robot.cycle,
                        label=robot.prop,
                        start=robot.d.time,
                        count=0,
                        missing=[],
                        smoothed=robot.prop == "apple",
                        peak_change_n=0.0,
                    )
                )
            log = self.release_log[-1]
            k = log["count"]
            require(k < STEPS, "unplanned release duration")
            # Read the pre-step contacts only for the independent online log.
            if not any(
                (a == robot.can and b in tables) or (b == robot.can and a in tables)
                for a, b in robot.d.contact.geom
            ):
                log["missing"].append(k)
            if log["smoothed"]:
                PROFILE.apply(grip, robot.side, k)
            previous = robot.d.ctrl[26:].copy()
            standard_drive()
            log["peak_change_n"] = max(
                log["peak_change_n"],
                float(np.max(np.abs(robot.d.ctrl[26:] - previous))),
            )
            log["count"] += 1
            if k + 1 == STEPS:
                print(
                    "RELEASE",
                    robot.cycle + 1,
                    robot.prop,
                    "missing",
                    log["missing"],
                    "peak step N",
                    round(log["peak_change_n"], 4),
                    flush=True,
                )

        grip.drive = drive

    def run(self):
        row = super().run()
        row["unload"] = dict(dt_s=DT, profile=asdict(PROFILE), windows=self.release_log)
        return row


def record(name):
    require(name not in ("plan", "scan", "windows"), "reserved name")
    report, trace = paths(name)
    require(not report.exists() and not trace.exists(), "choose an unused trial name")

    # The original recorder uses a fixed 'twenty' prefix for its temporary
    # control stream. Redirect it alongside the new report and trace.
    scratch = trace.with_suffix(".ctrl.part")
    require(not scratch.exists(), "unfinished command archive")

    def project_path(p):
        if Path(p).name == "v54_twenty_" + name + ".ctrl.part":
            return inside(scratch)
        return inside(p)

    with patch.multiple(
        twenty, RoundTrips=Smooth, signature=signature, paths=paths, inside=project_path
    ):
        return twenty.record(name)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main")
    result = record(parser.parse_args().name)
    require(
        result["success"] and result["physics"]["success"], "failed twenty transfers"
    )
