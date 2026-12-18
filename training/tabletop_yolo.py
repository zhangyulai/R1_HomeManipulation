"""Train a compact grid-based YOLO detector entirely on synthetic MuJoCo images."""

import argparse, json, time, hashlib, re
import cv2
import numpy as np

from scripts.safety import inside, guard
from vision.yolo import NAMES, STRIDE, TOP, BOTTOM, SIZE, preprocess, WEIGHTS


def _cluttered_model():
    """Retain the original decorative plate stack and tumbler as visual distractors.

    These five noncontact geoms belong only to the synthetic training/validation
    renderer. The independent test uses the actual deployment scene unchanged.
    """
    import mujoco as mj
    from xml.etree import ElementTree as ET
    from simulation import scene_builder, tabletop

    root = tabletop.build()
    world = root.find("worldbody")
    source = scene_builder.build(full=True).find("worldbody")
    for i, geom in enumerate(source):
        if geom.tag != "geom" or geom.get("type") != "cylinder" or geom.get("contype") != "0":
            continue
        xy = tuple(map(float, geom.get("pos", "").split()[:2]))
        if xy in ((0.792, 0.366), (0.859, 0.155)):
            world.insert(i, geom)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def make_data(count, seed, observe=None, *, clutter=False):
    """Render random tabletop resets. Instance segmentation is used for labels only."""
    import mujoco as mj
    from simulation.tabletop import model, SPECS

    rng = np.random.default_rng(seed)
    m = _cluttered_model() if clutter else model()
    d = mj.MjData(m)
    references = np.load(inside("assets/v6/vision_reference.npy"), allow_pickle=False)
    opts = mj.MjvOption()
    opts.geomgroup[:] = [1, 1, 1, 0, 1, 1]
    # Lookup from rendered geom IDs to object labels, keeping background pixels at zero.
    lookup = np.zeros(m.ngeom + 1, np.uint8)
    for j, name in enumerate(NAMES):
        lookup[np.flatnonzero(m.geom_bodyid == m.body(name).id)] = j + 1
    images = np.empty((count, SIZE[1], SIZE[0], 3), np.uint8)
    boxes = np.zeros((count, len(NAMES), 4), np.float32)
    with mj.Renderer(m, height=540, width=960, max_geom=2600) as renderer:
        for i in range(count):
            mj.mj_resetData(m, d)
            table_b = i % 6 == 0
            d.qpos[:37] = references[int(table_b)]
            # Small pose perturbations approximate docking and head control residuals.
            if rng.random() < 0.8:
                d.qpos[:2] += rng.uniform([-0.027, -0.017], [0.036, 0.017])
                d.qpos[35:37] += rng.uniform(-0.055, 0.055, size=2)
            rest = []
            for k, j in enumerate(rng.permutation(len(NAMES))):
                name = NAMES[j]
                a = int(m.joint(name + "_free").qposadr[0])
                for _ in range(500):
                    if k == 0:
                        x = rng.uniform(0.384, 0.461)
                        y = rng.choice([-1, 1]) * rng.uniform(0.096, 0.331)
                    else:
                        x, y = rng.uniform([0.368, -0.529], [0.894, 0.529])
                    if all((x - u) ** 2 + (y - v) ** 2 > 0.14**2 for u, v in rest):
                        rest.append((x, y))
                        break
                else:
                    raise ValueError("Could not place objects")
                if table_b and k == 0:
                    x, y = -0.55 + rng.choice([-1, 1]) * rng.uniform(0.145, 0.26), rng.uniform(
                        3.89, 3.998
                    )
                h = SPECS[name][1]
                theta = rng.uniform(-np.pi, np.pi) if rng.random() < 0.7 else 0.0
                d.qpos[a : a + 7] = [x, y, 0.74 + h / 2, np.cos(theta / 2), 0, 0, np.sin(theta / 2)]
            mj.mj_fwdPosition(m, d)
            renderer.update_scene(d, camera="head_camera", scene_option=opts)
            rgb = renderer.render()
            images[i] = preprocess(rgb)
            renderer.enable_segmentation_rendering()
            try:
                seg = renderer.render()[:, :, 0]
            finally:
                renderer.disable_segmentation_rendering()
            ids = lookup[seg]
            for j in range(len(NAMES)):
                # Exclude objects entirely occluded from view.
                mask = cv2.inRange(ids, j + 1, j + 1)
                if cv2.countNonZero(mask) < 90:
                    continue
                x, y, w, h = cv2.boundingRect(mask)
                if w > 6 and h > 7:
                    boxes[i, j] = (x, y, w, h)
            if observe is not None:
                observe(rgb.copy(), boxes[i], "B" if table_b else "A")
            if (i + 1) % 100 == 0:
                print("Rendered", i + 1, "/", count, flush=True)
    return images, boxes


def generate(prefix, seed, ntrain, nval):
    for split, initial, n in [("train", seed, ntrain), ("val", seed + 100000, nval)]:
        images, boxes = make_data(n, initial, clutter=True)
        path = inside(f".tmp/yolo_{prefix}_{split}.npz")
        np.savez(path, images=images, boxes=boxes, seed=initial)
        print(path.name, len(images), np.count_nonzero(boxes[:, :, 2]), flush=True)


def targets(boxes):
    """Predict centre offset, log width and height, objectness and class per cell."""
    n = len(boxes)
    target = np.zeros((n, (BOTTOM - TOP) // STRIDE, 960 // STRIDE, 6), np.float32)
    for i, objects in enumerate(boxes):
        for j, (x, y, w, h) in enumerate(objects):
            if w < 1:
                continue
            cx, cy = (x + w / 2) / STRIDE, (y - TOP + h / 2) / STRIDE
            for v in range(max(0, int(cy) - 1), min(int(cy) + 2, target.shape[1])):
                for u in range(max(0, int(cx) - 1), min(int(cx) + 2, target.shape[2])):
                    dx, dy = cx - u - 0.5, cy - v - 0.5
                    if max(abs(dx), abs(dy)) <= 0.81:
                        obj = np.exp(-1.35 * (dx * dx + dy * dy))
                        if obj > target[i, v, u, 0]:
                            target[i, v, u] = obj, dx, dy, np.log(w / 48), np.log(h / 48), j
    return target


def validate(net, x, boxes):
    import torch
    from vision.yolo import decode, iou

    net.eval()
    stats = np.zeros((len(NAMES), 3), int)
    errors = []
    with torch.inference_mode():
        ps = torch.cat([net(b) for b in x.split(16)]).permute(0, 2, 3, 1).numpy()
    for p, b in zip(ps, boxes):
        pred = decode(p)
        used = set()
        stats[:, 1] += b[:, 2] > 0
        for d in pred:
            j = NAMES.index(d["name"])
            stats[j, 2] += 1
            if j not in used and iou(d["box"], b[j]) >= 0.5:
                used.add(j)
                stats[j, 0] += 1
                dx = np.subtract(b[j], d["box"])
                errors.append(np.linalg.norm(dx[:2] + 0.5 * dx[2:]))
    tp, total, allpred = stats.sum(axis=0)
    return dict(
        frames=len(boxes),
        recall50=float(tp / max(total, 1)),
        precision50=float(tp / max(allpred, 1)),
        counts=dict(zip(NAMES, stats.tolist())),
        median_center_px=float(np.median(errors)) if errors else None,
    )


def label(tag):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", tag) or tag == "test":
        raise ValueError("Choose a short alphanumeric run label, e.g. trial01")
    return "_" + tag


def train(prefix, epochs, threads):
    import torch, torch.nn.functional as F
    from vision.yolo import network

    suffix = label(prefix)
    weights = inside(f"checkpoints/tabletop_yolo{suffix}.pt")
    report_path = inside(f"outputs/reports/yolo{suffix}.json")
    if weights.exists() or report_path.exists():
        raise FileExistsError("Use a different --run label to keep prior training results.")
    torch.manual_seed(1027903)
    torch.set_num_threads(threads)
    nets = network().to(memory_format=torch.channels_last)
    nets[-1].bias.data[0] = -3.6
    arrays = []
    for split in ("train", "val"):
        with np.load(inside(f".tmp/yolo_{prefix}_{split}.npz")) as f:
            arrays.append(
                (
                    torch.from_numpy(f["images"]).permute(0, 3, 1, 2).float() / 127.5 - 1,
                    f["boxes"],
                    int(f["seed"]),
                )
            )
    (x, b, train_seed), (xv, bv, val_seed) = arrays
    y = torch.from_numpy(targets(b))
    optimizer = torch.optim.AdamW(nets.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00018)
    start = time.monotonic()
    best = -1
    for epoch in range(epochs):
        nets.train()
        for ix in torch.randperm(len(x)).split(16):
            x0 = x[ix]
            x0 = x0 * torch.empty((len(ix), 3, 1, 1)).uniform_(0.92, 1.08) + torch.empty(
                (len(ix), 1, 1, 1)
            ).uniform_(-0.11, 0.11)
            t = y[ix]
            p = nets(x0).permute(0, 2, 3, 1)
            o = t[..., 0]
            mask = o > 0
            obj = p[..., 0]
            objloss = F.binary_cross_entropy_with_logits(obj, o, reduction="none") * (
                obj.sigmoid() - o
            ).abs().pow(1.7)
            objloss = objloss.sum() / mask.sum().clamp_min(1)
            a = p[mask]
            g = t[mask]
            cls = F.cross_entropy(a[:, 5:], g[:, 5].long())
            loc = F.smooth_l1_loss(a[:, 1:5], g[:, 1:5], beta=0.15)
            loss = 6 * objloss + cls + 7 * loc
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch in (0, 1, 3, 5, 7) or (epoch + 1) % 4 == 0 or epoch == epochs - 1:
            metrics = validate(nets, xv, bv)
            score = metrics["recall50"] + metrics["precision50"]
            print(
                epoch + 1,
                "time",
                round(time.monotonic() - start, 1),
                "loss",
                round(float(loss.detach()), 4),
                metrics,
                flush=True,
            )
            if score >= best:
                best = score
                tmp = inside(f".tmp/yolo{suffix}_export.pt")
                torch.save(dict(classes=NAMES, weights=nets.state_dict()), tmp)
                tmp.replace(weights)
                report = dict(
                    model="Tabletop YOLO, anchor-free 2D grid",
                    classes=NAMES,
                    num_parameters=sum(p.numel() for p in nets.parameters()),
                    train_frames=len(x),
                    train_seed=train_seed,
                    val_seed=val_seed,
                    epoch=epoch + 1,
                    validation=metrics,
                    counts_order=["true_positive", "visible", "predicted"],
                    sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                )
                report_path.write_text(json.dumps(report, indent=2))


def test(count=300, seed=913346, *, run=None):
    """Evaluate the deployed prediction path on an independent collection of images."""
    from vision.yolo import Detector, iou

    suffix = label(run) if run is not None else ""
    weights = inside(f"checkpoints/tabletop_yolo{suffix}.pt" if suffix else WEIGHTS)
    model = Detector(weights)
    rows = []
    times = []
    model.predict(np.zeros((540, 960, 3), np.uint8))

    def measure(rgb, gt, table):
        t = time.perf_counter()
        pred = model.predict(rgb)
        times.append((time.perf_counter() - t) * 1000)
        stats = np.zeros((len(NAMES), 3), int)
        stats[:, 1] = gt[:, 2] > 0
        matched = set()
        for det in pred:
            j = NAMES.index(det["name"])
            stats[j, 2] += 1
            if j not in matched and iou(det["box"], gt[j]) >= 0.5:
                matched.add(j)
                stats[j, 0] += 1
        rows.append((table, stats))

    make_data(count, seed, observe=measure)

    def metrics(group):
        selected = [arr for t, arr in rows if group is None or group == t]
        byclass = np.sum(selected, axis=0)
        tp, nobj, nprop = byclass.sum(axis=0)
        return dict(
            frames=len(selected),
            recall50=float(tp / max(nobj, 1)),
            precision50=float(tp / max(nprop, 1)),
            tp=int(tp),
            visible=int(nobj),
            predicted=int(nprop),
            counts=dict(zip(NAMES, byclass.tolist())),
        )

    report = dict(
        seed=seed,
        weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        detector="YOLO 5-class head RGB, tabletop crop",
        score_threshold=model.threshold,
        assignment="Greedy, same class, IoU >= 0.50, visible geom bounding boxes with >=90 pixels, width >=7 and height >=8",
        counts_order=["true_positive", "visible", "predicted"],
        detection_ms_excluding_render_cpu=dict(
            median=float(np.median(times)), p95=float(np.percentile(times, 95))
        ),
        total=metrics(None),
        table_A=metrics("A"),
        table_B=metrics("B"),
    )
    inside(f"outputs/reports/yolo{suffix}_test.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(json.dumps(report, indent=2), flush=True)


def main():
    guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Reproduce training in a separate checkpoint, preserving the deployed model",
    )
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--run", help="Label of new training run or existing labelled checkpoint to evaluate"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.train:
        args.run = args.run or "retrain"
        suffix = label(args.run)
        if inside(f"checkpoints/tabletop_yolo{suffix}.pt").exists():
            parser.error("Existing run. Choose a different --run label.")
        try:
            generate(args.run, 523001, 1152, 180)
            train(args.run, 24, args.threads)
        finally:
            for split in ("train", "val"):
                inside(f".tmp/yolo_{args.run}_{split}.npz").unlink(missing_ok=True)
    test(run=args.run)


if __name__ == "__main__":
    main()
