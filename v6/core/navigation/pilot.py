from .mission import Mission
from .layouts import *
from v51.revisit import assess
from v41.hand import select
from vision.yolo import Detector
from argparse import ArgumentParser
from field.evaluation import _TRIM
import numpy as np
import cv2


def prep(seed, index):
    return np.array(
        read_json(survey.report("holdout_plan"))["apartments"][seed % 10]["starts"][
            index
        ]["start"]
    )


if __name__ == "__main__":
    guard()
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--order", default="can")
    p.add_argument("--hide", type=int, default=0)
    p.add_argument("--arm", default="auto")
    a = p.parse_args()
    net = Detector()
    for idx in a.indices:
        seed = 8510 + idx // 10
        cv2.setRNGSeed(seed)
        t = Mission(seed, a.order.split(","), net, prep(seed, idx % 10), True)
        t.hide_first = a.hide
        select(t, a.arm)
        r = survey.clean(assess(t.run()))
        write(report(f"pilot_{a.label}_{idx}"), r)
        print(
            "RESULT",
            seed,
            idx,
            r["success"],
            r["reason"],
            r["duration_s"],
            r["completed"],
            r["collision"][:1],
            r["pose_error"],
            flush=True,
        )
        del t
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)
