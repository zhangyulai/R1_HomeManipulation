"""Capture actual controller inputs during the very same integration as the movie."""

from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from field.archive import FIELDS, META, put, array_hash
from scripts.safety import inside
from scripts.check_media import digest


def capture(task, name):
    folder = inside("outputs/sensors")
    folder.mkdir(exist_ok=True)
    out = inside(folder / f"v41_{name}.npz")
    tmp = inside(str(out) + ".part")
    eyes = task.vision
    original = eyes.observe
    checks = []
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1) as stream:

        def watch(d, cam, stage):
            f = original(d, cam, stage)
            # Save the impaired exposure before any downstream recognition.
            for key in FIELDS:
                put(stream, f"{key}_{len(checks):04d}", getattr(f, key))
            checks.append([array_hash(getattr(f, key)) for key in FIELDS])
            if eyes.gallery and eyes.gallery[-1][0] is f:
                eyes.gallery[-1] = (SimpleNamespace(rgb=f.rgb), eyes.gallery[-1][1])
            return f

        eyes.observe = watch
        try:
            row = task.run()
        finally:
            eyes.observe = original
        events = row["observations"]
        if len(checks) != len(events) or len(events) != row["views"]:
            raise RuntimeError("Missing exposures")
        for key in META:
            put(stream, key, [v[key] for v in events])
        put(stream, "seed", [task.seed])
        put(stream, "order", task.order)
        put(stream, "hashes", checks)
    tmp.replace(out)
    row["sensors"] = dict(
        sha256=digest(out), frames=len(checks), file=out.name, fields=list(FIELDS)
    )
    return row


def check(name, row):
    info = row["sensors"]
    out = inside(f"outputs/sensors/v41_{name}.npz")
    if info["sha256"] != digest(out):
        raise ValueError("archive digest")
    events = row["observations"]
    with np.load(out, allow_pickle=False) as a:

        def same(key, expected):
            if not np.array_equal(a[key], expected):
                raise ValueError("sensor mismatch " + key)

        same("order", row["order"])
        same("seed", [row["seed"]])
        for key in META:
            same(key, [v[key] for v in events])
        hashes = a["hashes"]
        if (
            hashes.shape != (len(events), len(FIELDS))
            or len(events) != info["frames"]
            or len(events) != row["views"]
        ):
            raise ValueError("view count")
        for i, e in enumerate(events):
            for j, k in enumerate(FIELDS):
                x = a[f"{k}_{i:04d}"]
                if array_hash(x) != hashes[i, j] or not np.isfinite(x).all():
                    raise ValueError("corrupt exposure")
                if (
                    x.shape
                    != {"rgb": (540, 960, 3), "depth": (540, 960), "K": (3, 3)}[k]
                ):
                    raise ValueError("unexpected shape " + str(x.shape))
        return dict(
            ok=True,
            frames=len(events),
            cameras={
                c: sum(v["camera"] == c for v in events)
                for c in sorted(set(a["camera"].tolist()))
            },
        )
