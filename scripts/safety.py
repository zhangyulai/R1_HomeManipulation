"""Restrict all generated files and model paths to the verified project."""

from pathlib import Path
import os, stat
from scripts.layout import physical

ROOT = Path("/home/zyl/EmbodiedProjects/R1_HomeManipulation")
if Path.cwd().resolve() != ROOT or Path(__file__).resolve().parent.parent != ROOT:
    raise RuntimeError("Please launch from " + str(ROOT))


def inside(path):
    p = Path(path)
    if ".." in p.parts:
        raise ValueError(path)
    if not p.is_absolute():
        p = ROOT / p
    if p.is_relative_to(ROOT):
        p = ROOT / physical(p.relative_to(ROOT))
    if not p.resolve().is_relative_to(ROOT):
        raise ValueError(path)
    cursor = ROOT
    for n in p.relative_to(ROOT).parts:
        cursor = cursor / n
        if cursor.is_symlink() or cursor.is_file() and cursor.stat().st_nlink != 1:
            raise ValueError(cursor)
    return p


def guard():
    for p in ROOT.iterdir():
        inside(p)
        if p.name.startswith(".") or p.name == "third_party":
            continue
        if p.is_dir():
            for path, folders, files in os.walk(p, followlinks=False):
                for name in folders + files:
                    file = Path(path) / name
                    st = file.lstat()
                    if stat.S_ISLNK(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink != 1):
                        raise ValueError(file)


if __name__ == "__main__":
    guard()


def private_guard():
    """Reject non-local links before entering the runtime, even in generated dirs."""
    for folder in (".venv", ".cache", ".tmp", ".runtime", "third_party"):
        parent = inside(folder)
        for path, dirs, files in os.walk(parent, followlinks=False):
            for name in dirs + files:
                f = Path(path) / name
                st = f.lstat()
                if stat.S_ISLNK(st.st_mode):
                    if f == ROOT / ".venv/lib64" and f.resolve() == ROOT / ".venv/lib":
                        continue
                    raise ValueError(f)
                if stat.S_ISREG(st.st_mode) and st.st_nlink != 1:
                    raise ValueError(f)


def prepare():
    guard()
    private_guard()
    for folder in (
        ".tmp",
        ".runtime/home",
        ".runtime/config",
        ".runtime/data",
        "logs",
        "outputs/images",
        "outputs/videos",
        "outputs/reports",
        "outputs/traces",
        "assets/scenes/train",
        "assets/scenes/home",
        "assets/scenes/interactive",
        "checkpoints",
    ):
        inside(folder).mkdir(parents=True, exist_ok=True)
    for folder in (
        "pip",
        "uv",
        "torch",
        "huggingface",
        "matplotlib",
        "numba",
        "cuda",
        "warp",
        "triton",
        "gl",
        "pycache",
    ):
        inside(".cache/" + folder).mkdir(parents=True, exist_ok=True)
