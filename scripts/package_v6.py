"""Package either the offline films and reports, or the complete reproducible project."""

from argparse import ArgumentParser
from hashlib import sha256
import re
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
from scripts.safety import guard, private_guard, inside, ROOT
from scripts.check_media import read_json, digest, require

PREFIX = "R1_HomeManipulation_V6_0"
INFO = """解压整个目录，用浏览器打开 v6.html，保留 outputs 的相对位置。
两段 1080p 视频均为原速连续仿真，支持跳转对应章节。右下角三路画面是头部和双腕相机同步重绘。
网页内置首次探索的三维点云、十套住宅实测栅格图和逐次规划站位。失败也可查看原始报告。
拥堵、遮挡和连续取送是单独实验，未计入首次到访的 100 次盲测。
本包用于观看和查阅，不含仿真环境、训练权重或大体积传感器数据。
"""


REQUIRED_FILES = (
    "README.md",
    "release-data.json",
    "PROGRESS.md",
    "runtime.env",
    "requirements.txt",
    ".gitignore",
    "run.py",
    "v6.html",
    "v6_layouts.html",
    "third_party/nerv-assets/LICENSE",
    "third_party/nerv-assets/README.md",
    "third_party/nerv-assets/build/apt-g1.xml",
    # This interrupted command stream is evidence, not an unfinished export.
    "outputs/traces/v6_relay_main.ctrl.part",
)
DIRECTORIES = (
    "assets",
    "whole_table",
    "configs",
    "controllers",
    "vision",
    "manipulation",
    "navigation",
    "simulation",
    "tasks",
    "training",
    "rendering",
    "scripts",
    "tests",
    "checkpoints",
    "outputs",
    "logs/ppo_tensorboard",
    "third_party/unitree_ros",
    "third_party/sonic",
    "third_party/lerobot",
    "third_party/nerv-assets/decor",
    "third_party/nerv-assets/textures/house3",
    "autonomy",
    "field",
    "v6",
)


def stream_digest(stream):
    h = sha256()
    while block := stream.read(1 << 20):
        h.update(block)
    return h.hexdigest()


def sources(demo):
    if demo:
        items = {
            "v6.html",
            "outputs/reports/v6_trials.csv",
            "outputs/reports/v6_clutter.html",
            "outputs/reports/v6_crowd_timeline.html",
        }
        for n in ("arrival", "relay"):
            items.add("outputs/videos/v6_" + n + ".mp4")
            items.add("outputs/images/v6_" + n + ".png")
        items.update(
            p.relative_to(ROOT).as_posix()
            for p in inside("outputs/reports").glob("v6_*.json")
        )
        return {s: inside(s) for s in sorted(items)}
    files = {key: inside(key) for key in REQUIRED_FILES}
    for folder in DIRECTORIES:
        for p in sorted(inside(folder).rglob("*")):
            if {".git", "__pycache__"}.intersection(p.parts):
                continue
            if p.suffix not in (".pyc", ".part", ".pid", ".lock") and p.is_file():
                files[p.relative_to(ROOT).as_posix()] = inside(p)
    for key, p in files.items():
        if not p.is_file():
            raise FileNotFoundError(key)
    docs = ["README.md", "PROGRESS.md"] + [
        k for k in files if k.startswith("outputs/reports/") and k.endswith(".md")
    ]
    for doc in docs:
        for link in re.findall(r"\]\(([^)]+)\)", files[doc].read_text()):
            if link.startswith(("https://", "http://", "#")):
                continue
            key = (
                (files[doc].parent / link.split("#")[0])
                .resolve()
                .relative_to(ROOT)
                .as_posix()
            )
            if key not in files:
                raise ValueError((doc, link))
    return files


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--list-only", action="store_true")
    a = p.parse_args()
    guard()
    private_guard()
    files = sources(a.demo)
    print(
        "Selected",
        len(files),
        sum(f.stat().st_size for f in files.values()),
        flush=True,
    )
    if a.list_only:
        return
    proof = read_json("outputs/reports/v6_verify.json")
    require(
        proof["verified"]
        and proof["page"] == digest("v6.html")
        and proof["spreadsheet"] == digest("outputs/reports/v6_trials.csv"),
        "stale page",
    )
    if not a.demo:
        from v6.verify import verify

        require(verify() == proof, "recheck reports")
    name = PREFIX + ("_Demo" if a.demo else "") + ".zip"
    path = inside(".tmp/" + name)
    hashes = {}
    store = {
        ".mp4",
        ".npz",
        ".png",
        ".jpeg",
        ".jpg",
        ".pt",
        ".onnx",
        ".zip",
        ".gz",
        ".npy",
    }
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for k, f in sorted(files.items()):
            with f.open("rb") as src:
                hashes[k] = stream_digest(src)
            z.write(
                f,
                k,
                compress_type=ZIP_STORED if f.suffix.lower() in store else ZIP_DEFLATED,
            )
        if a.demo:
            data = INFO.encode()
            hashes["打开说明.txt"] = sha256(data).hexdigest()
            z.writestr("打开说明.txt", data)
        manifest = "".join(f"{v}  {k}\n" for k, v in hashes.items()).encode()
        z.writestr("SHA256SUMS", manifest)
    print("Checking", path.stat().st_size, flush=True)
    with ZipFile(path) as z:
        require(
            len(z.namelist()) == len(hashes) + 1 and z.read("SHA256SUMS") == manifest,
            "manifest",
        )
        for k, h in hashes.items():
            with z.open(k) as f:
                require(stream_digest(f) == h, k)
    sig = digest(path) + "  " + name + "\n"
    path.replace(inside(name))
    inside(name + ".sha256").write_text(sig)
    print("Verified", len(hashes), sig, flush=True)


if __name__ == "__main__":
    main()
