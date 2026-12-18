"""Run a sequence of requests without resetting the physics clock."""

import argparse, re
from scripts.safety import guard, inside
from whole_table.cli import live
from vision.yolo import Detector
from .objects import catalogue
from .mission import Mission
from .evaluation import signature

WORDS = {
    "可乐": "can",
    "易拉罐": "can",
    "水瓶": "bottle",
    "瓶子": "bottle",
    "瓶装水": "bottle",
    "杯子": "cup",
    "咖啡杯": "cup",
    "苹果": "apple",
    "纸盒": "box",
    "盒子": "box",
    "果酱": "jam",
    "柠檬": "lemon",
}
MIXED = (3261004, ["box", "cup", "bottle"], False)
PRESETS = {
    "demo": (900012, ["can", "bottle", "apple"], False),
    "variants": (900016, ["jam", "lemon"], False),
    "recovery": (900000, ["can"], True),
}


def parse_request(text):
    # A finite keyword grammar. Do not silently execute negative or partial requests.
    if re.search("不要|别|不搬|停止|取消|先后颠倒|不能|[不没]|换成", text):
        raise ValueError("Unsupported instruction. Use a positive list of items.")
    pattern = "|".join(sorted(WORDS, key=len, reverse=True))
    matches = re.findall(pattern, text)
    rest = re.sub(pattern, "", text)
    rest = re.sub(
        r"帮我|请|从|去|厨房|找|一[个罐瓶杯盒份]|把|拿|搬|送|到|客厅|桌上|桌面|放|在|依次|先|然后|接着|再|和|最后|上|[、，。,.\s]",
        "",
        rest,
    )
    if rest or not matches:
        raise ValueError(
            "Unrecognized words. Use --order or a list such as 可乐、水瓶、苹果"
        )
    return [WORDS[item] for item in matches]


def sheet(gallery, name):
    from PIL import Image, ImageDraw, ImageFont

    selected = []
    for index in sorted({k["cycle"] for _, k in gallery}):
        for stage in (
            "explore",
            "survey",
            "before_close",
            "traffic",
            "place_scan",
            "after_release",
        ):
            items = [
                s for s in gallery if s[1]["stage"] == stage and s[1]["cycle"] == index
            ]
            if items:
                selected.append(items[0] if stage == "explore" else items[-1])
    if not selected:
        return
    out = Image.new("RGB", (3 * 424, 352 * ((len(selected) + 2) // 3)), "#111922")
    draw = ImageDraw.Draw(out)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    for i, (frame, k) in enumerate(selected):
        x, y = 424 * (i % 3), 352 * (i // 3)
        tile = Image.fromarray(frame.rgb)
        layer = ImageDraw.Draw(tile)
        for obj in k.get("objects", []):
            a, b, w, h = obj["box"]
            color = "#74ffd6" if obj["label"] == k["target"] else "#fbbc66"
            layer.rectangle((a, b, a + w, b + h), outline=color, width=2)
            layer.text(
                (a, max(0, b - 21)),
                obj["label"],
                fill=color,
                stroke_width=2,
                stroke_fill="black",
                font=font,
            )
        tile.thumbnail((416, 312))
        out.paste(tile, (x + 4, y + 4))
        caption = (
            f"{k['t']:6.2f}s   {k['camera']}   /   {k['stage']}   /   {k['target']}"
        )
        draw.text((x + 9, y + 320), caption, fill="#e3ecef", font=font)
    out.save(inside(f"outputs/images/v4_{name}_control.png"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--order")
    group.add_argument("--request")
    p.add_argument("--seed", type=int, default=900012)
    p.add_argument("--name", default="sample")
    for arg in ["audit", "miss", "live", "smoke", "reserve"]:
        p.add_argument("--" + arg, action="store_true")
    o = p.parse_args()
    try:
        order = (
            parse_request(o.request)
            if o.request is not None
            else [
                w.strip()
                for w in ("can,bottle,apple" if o.order is None else o.order).split(",")
            ]
        )
        catalogue(order)
    except ValueError as e:
        p.error(str(e))
    if (
        not re.fullmatch("[a-z][a-z0-9_]{0,40}", o.name)
        or o.name.endswith("_video")
        or o.name
        in {
            "loop",
            "odometry",
            "planes",
            "sequence",
            "sequence_plan",
            "variants_initial",
            "planes_raw",
            "sensor_checks",
            "evaluation",
            "plan",
            "verify",
            "pilot",
            "tests",
            "comparison",
            "replay",
            "replay_initial",
            "archive",
            "reserve",
            "reserve_plan",
            "review",
            "results",
            "archive_initial",
            "decoded",
        }
    ):
        p.error("Use a short name such as sample")
    if o.name == "mixed" and (
        not o.reserve or not o.audit or (o.seed, order, o.miss) != MIXED
    ):
        p.error("Use a custom label such as sample")
    if o.name in PRESETS and (
        o.reserve or not o.audit or (o.seed, order, o.miss) != PRESETS[o.name]
    ):
        p.error("Reserved delivery label. Choose --name sample")
    guard()
    controller, version = Mission, signature
    if o.reserve:
        from . import packing

        controller, version = packing.PackingMission, packing.signature
    t = controller(
        o.seed,
        order,
        Detector(),
        verbose=True,
        audit=o.audit,
        archive=not (o.live or o.smoke),
    )
    t.fault_once = o.miss
    if o.live or o.smoke:
        return live(t, o.smoke)
    row = t.run()
    row.update(control_sha256=version(), fault_injected=o.miss)
    if o.reserve:
        row["reserve"] = True
    t.save(row, o.name)
    sheet(t.vision.gallery, o.name)
    print(
        o.name,
        row["order"],
        row["duration_s"],
        "success",
        row["success"],
        "steps",
        row["steps"],
        "completed",
        row["completed"],
    )
    if not row["success"]:
        raise SystemExit(row["reason"])
    if o.audit and not row["physics"]["success"]:
        raise SystemExit(row["physics"]["reason"])


if __name__ == "__main__":
    main()
