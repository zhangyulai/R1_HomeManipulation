"""Preserve and compare a stopped control stream with an independent reset.

The first stream is never fed to the controller. Its SHA256 can be compared
even when .part files are omitted from a distribution. Matching is only a
reproducibility check; the interrupted run is never counted as a delivery.
"""

from argparse import ArgumentParser
from hashlib import sha256
import io
from zipfile import ZipFile
import numpy as np

from scripts.safety import guard, inside
from scripts.check_media import read_json, require, digest
from tasks.tabletop_cli import write
from .relay_plan import paths


def seal(path, data):
    if path.exists():
        require(read_json(path) == data, "existing comparison changed")
    else:
        write(path, data)


def retain():
    root = inside("outputs/reports")
    old = inside("outputs/traces/v6_relay_main.ctrl.part")
    require(old.is_file() and old.stat().st_size % (30 * 8) == 0, "not a motor stream")
    log = inside(".tmp/v6/relay_main.log")
    saved = inside(root / "v6_relay_interrupted.log")
    if not saved.exists():
        with saved.open("xb") as file:
            file.write(log.read_bytes())
    require(digest(saved) == digest(log), "log changed")
    lines = saved.read_text().splitlines()
    done = [x for x in lines if x.startswith("DONE ")]
    steps = old.stat().st_size // (30 * 8)
    row = dict(
        name="main",
        started_utc="2026-12-17 06:20:21",
        observed_termination_utc="2026-12-17 06:35:22",
        exit_status=143,
        reason="Terminated after approximately 900 wall seconds; sender unknown. No timeout in the Python program or its shell command.",
        sealed=False,
        success=False,
        complete_legs=len(done),
        last_message=lines[-1],
        log=saved.name,
        log_sha256=digest(saved),
        plan=digest(paths("plan")[0]),
        file=old.name,
        encoding="little-endian float64, 30 motor commands per row",
        saved_steps=steps,
        saved_seconds=steps / 500,
        prefix_sha256=digest(old),
    )
    seal(paths("interrupted")[0], row)
    return row


def compare(name):
    row = read_json(paths("interrupted")[0])
    target, trace = paths(name)
    completed = read_json(target)
    require(
        completed["plan"] == row["plan"] == digest(paths("plan")[0]), "plan mismatch"
    )
    require(completed["trace_sha256"] == digest(trace), "bad motor archive")
    count = row["saved_steps"]
    h = sha256()
    with ZipFile(trace) as z, z.open("commands.npy") as f:
        fmt = np.lib.format
        require(fmt.read_magic(f) == (1, 0), "unexpected npy")
        shape, fortran, dt = fmt.read_array_header_1_0(f)
        require(
            dt == np.dtype("<f8")
            and not fortran
            and shape == (completed["steps"], 30)
            and shape[0] > count,
            "command layout",
        )
        n = count * dt.itemsize * 30
        while n:
            chunk = f.read(min(1048576, n))
            require(chunk, "incomplete archive")
            h.update(chunk)
            n -= len(chunk)
    report = dict(
        original=digest(paths("interrupted")[0]),
        new=digest(target),
        prefix_sha256=h.hexdigest(),
        equal=h.hexdigest() == row["prefix_sha256"],
        steps=count,
        seconds=count / 500,
        total_steps=completed["steps"],
    )
    seal(paths("prefix")[0], report)
    return report


if __name__ == "__main__":
    guard()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--retain", action="store_true")
    parser.add_argument("--name", default="repeat")
    o = parser.parse_args()
    print(retain() if o.retain else compare(o.name))
