"""Negative control. Repeat case 0 without withdrawing the chair until 900 s.
The task should time out on the near side of the seat, still holding the can.
This is reported as a failed delivery. Neither this run nor the pilot runs are
counted among the twenty independent deliveries.
"""

from dataclasses import replace, asdict
import cv2
from scripts.check_media import require, read_json
from scripts.safety import guard
from v51.survey import clean
from vision.yolo import Detector
from .crowd_campaign import freeze, name
from .crowd_trials import scene, target, one


def challenge(p):
    return replace(scene.draw(0, p["nonce"]), withdraw=900.0)


if __name__ == "__main__":
    guard()
    cv2.setNumThreads(1)
    c = challenge(freeze())
    require(target(name(0)).exists(), "run campaign first")
    if not target("blocked").exists():
        one(c, "blocked", Detector())
    failure = read_json(target("blocked"))
    require(failure["case"] == clean(asdict(c)), "wrong negative control")
    print(failure["row"]["reason"])
