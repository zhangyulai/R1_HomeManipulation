"""Run a complete R1 task without resetting between deliveries."""

import argparse
import re
from unittest.mock import patch
from scripts.safety import guard, inside
from vision.yolo import Detector
from whole_table.cli import live
from field import cli
from .aisle import control
from .hand import select, signed
from .objects import WORDS, catalogue

PRESETS = {
    "five": (901222, ["tea", "shampoo", "plum", "honey", "milk"]),
    "cola": (900012, ["can"]),
}
RESERVED = {
    "objects",
    "localization",
    "challenge",
    "plan",
    "evaluation",
    "verify",
    "pilot",
    "tests",
    "live",
    "page",
    "archive",
    "preliminary",
    "right",
    "right_plan",
    "narrow",
    "contrast",
    "contrast_archive",
    "audit",
    "comparison",
}


def select_controller(order, narrow):
    controller, version = control(order)
    if narrow:
        from .narrow import Narrow
        from scripts.check_media import digest
        from autonomy.benchmark import digest as canonical

        return Narrow, canonical([version, digest("v41/narrow.py")])
    return controller, version


def parse(text):
    with patch.dict(cli.WORDS, WORDS):
        return cli.parse_request(text)


def main():
    guard()
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--order")
    group.add_argument("--request")
    p.add_argument(
        "--enhanced",
        action="store_true",
        help="Try a wider navigation margin and supplement missing carton fits",
    )
    p.add_argument("--narrow", action="store_true")
    p.add_argument("--arm", choices=("auto", "left", "right"), default="auto")
    p.add_argument("--seed", type=int, default=900012)
    p.add_argument("--name", default="sample")
    for k in ("live", "smoke", "miss", "audit"):
        p.add_argument("--" + k, action="store_true")
    o = p.parse_args()
    try:
        order = (
            parse(o.request)
            if o.request is not None
            else [
                s.strip()
                for s in (o.order if o.order is not None else "can").split(",")
            ]
        )
        catalogue(order)
    except ValueError as exc:
        p.error(str(exc))
    if (
        not re.fullmatch("[a-z][a-z0-9_]{0,40}", o.name)
        or o.name.endswith(("_video", "_control"))
        or o.name.startswith("diagnostic_")
        or o.name in RESERVED
    ):
        p.error("Choose a short, unused output name")
    if o.name in PRESETS and (
        (o.seed, order) != PRESETS[o.name]
        or not o.audit
        or o.miss
        or o.arm != "auto"
        or o.narrow
        or o.enhanced
    ):
        p.error(
            "This label belongs to an audited showcase. Use --name sample for custom missions."
        )
    if o.narrow and len(order) < 4:
        p.error("Use --narrow only with 4 or 5 items.")
    controller, version = select_controller(order, o.narrow)
    if o.enhanced:
        from .margin import construct, revision
        from functools import partial

        controller = partial(construct, controller)
        extended = revision(version)
    t = controller(
        o.seed,
        order,
        Detector(),
        verbose=True,
        audit=o.audit,
        archive=not (o.smoke or o.live),
    )
    select(t, o.arm)
    t.fault_once = o.miss
    if o.live or o.smoke:
        return live(t, o.smoke)
    if o.audit:
        from .sensors import capture

        row = capture(t, o.name)
    else:
        row = t.run()
    if version != select_controller(order, o.narrow)[1]:
        raise RuntimeError("Control changed during simulation")
    if o.enhanced:
        if extended != revision(version):
            raise RuntimeError("Alternate controller changed")
        version = extended
    row.update(
        enhanced=o.enhanced,
        control_sha256=signed(version, o.arm),
        fault_injected=o.miss,
        requested_arm=o.arm,
        narrow=o.narrow,
    )
    t.save(row, o.name)
    with patch.object(
        cli, "inside", lambda _: inside(f"outputs/images/v41_{o.name}_control.png")
    ):
        cli.sheet(t.vision.gallery, o.name)
    print(
        o.name,
        row["order"],
        row["duration_s"],
        row["success"],
        row["steps"],
        row["completed"],
    )
    if not row["success"]:
        raise SystemExit(row["reason"])
    if o.audit and not row["physics"]["success"]:
        raise SystemExit(row["physics"]["reason"])


if __name__ == "__main__":
    main()
