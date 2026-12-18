"""Small single-shot 5-class YOLO detector for the head RGB camera, CPU only."""

import numpy as np
import cv2
from scripts.safety import inside

NAMES = ("can", "bottle", "cup", "apple", "box")
WEIGHTS = "checkpoints/tabletop_yolo.pt"
STRIDE = 16
TOP, BOTTOM = 112, 384
SCALE = 4
SIZE = (960 // SCALE, (BOTTOM - TOP) // SCALE)


def preprocess(rgb):
    if rgb.shape != (540, 960, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 960 by 540 RGB uint8 pixels from head_camera")
    return cv2.resize(rgb[TOP:BOTTOM], SIZE, interpolation=cv2.INTER_AREA)


def network():
    import torch.nn as nn

    def conv(c, n, s=1):
        return nn.Sequential(nn.Conv2d(c, n, 3, s, 1, bias=False), nn.BatchNorm2d(n), nn.SiLU())

    return nn.Sequential(
        conv(3, 16, 2),
        conv(16, 24),
        conv(24, 32, 2),
        conv(32, 48),
        conv(48, 48),
        nn.Conv2d(48, 5 + len(NAMES), 1),
    )


def iou(a, b):
    x, y, w, h = a
    u, v, r, s = b
    overlap = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return overlap / max(1, w * h + r * s - overlap)


def decode(prediction, threshold=0.20):
    rows, cols = np.nonzero(prediction[:, :, 0] > np.log(threshold / (1 - threshold)))
    if not len(rows):
        return []
    raw = prediction[rows, cols]
    cls = raw[:, 5:]
    prob = np.exp(cls - cls.max(axis=1, keepdims=True))
    frac = prob / prob.sum(axis=1, keepdims=True)
    scores = (1 / (1 + np.exp(-raw[:, 0]))) * frac.max(axis=1)
    labels = cls.argmax(axis=1)
    centers = (np.stack((cols, rows), axis=1) + 0.5 + raw[:, 1:3]) * STRIDE + [0, TOP]
    sizes = np.exp(np.clip(raw[:, 3:5], -2, 1.5)) * 48
    start = np.maximum(np.rint(centers - sizes / 2), [0, 0]).astype(int)
    end = np.minimum(np.rint(centers + sizes / 2), [960, 540]).astype(int)
    result = []
    for i in np.argsort(-scores):
        if scores[i] < threshold:
            continue
        name = NAMES[labels[i]]
        box = [*start[i].tolist(), *(end[i] - start[i]).tolist()]
        if min(box[2:]) < 6 or any(d["name"] == name and iou(box, d["box"]) > 0.33 for d in result):
            continue
        result.append(dict(name=name, box=box, score=float(scores[i])))
    return result


class Detector:
    def __init__(self, weights=WEIGHTS, threshold=0.20):
        import torch

        self.threshold = threshold
        state = torch.load(inside(weights), map_location="cpu", weights_only=True)
        if tuple(state["classes"]) != NAMES:
            raise ValueError("YOLO label order mismatch")
        self.net = network().eval()
        self.net.load_state_dict(state["weights"])
        self.net.to(memory_format=torch.channels_last)

    def predict(self, rgb):
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(preprocess(rgb))[None].permute(0, 3, 1, 2).float() / 127.5 - 1
            pred = self.net(x)[0].permute(1, 2, 0).numpy()
        return decode(pred, self.threshold)
