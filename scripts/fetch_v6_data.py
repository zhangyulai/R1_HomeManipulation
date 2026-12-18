"""Download and verify the optional V6 recordings and replay data, using only Python."""

import argparse
from contextlib import contextmanager
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/zhangyulai/R1_HomeManipulation/releases/download/"
GROUPS = ("arrival", "relay", "evidence")


def local(name):
    path = ROOT
    for part in name.split("/"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in (".", ".."):
            raise ValueError(f"无效路径 {name}")
        path /= part
        if path.is_symlink():
            raise ValueError(f"拒绝使用符号链接 {path}")
    return path


def verify(stream, item, out=None):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(1 << 20):
        size += len(block)
        if size > item["size"]:
            raise ValueError("文件超出清单大小")
        digest.update(block)
        if out is not None:
            out.write(block)
    if size != item["size"] or digest.hexdigest() != item["sha256"]:
        raise ValueError(f"大小或 SHA-256 不符 {item.get('path') or item['name']}")


@contextmanager
def install(path):
    """Publish the finished file atomically, without replacing an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        yield tmp
        tmp.flush()
        os.link(tmp.name, path)


def fetch(url, part, target):
    if target.exists():
        with target.open("rb") as stream:
            verify(stream, part)
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response, install(target) as tmp:
                verify(response, part, tmp)
            return
        except (OSError, HTTPException, ValueError) as exc:
            if attempt == 2:
                raise
            print(f"下载中断，准备重试 {exc}", file=sys.stderr)
            time.sleep(2 ** (attempt + 1))


def restore(group, data, version, check):
    missing = {}
    for item in data["files"]:
        name = item["path"]
        if group == "evidence":
            if not re.fullmatch(r"outputs/(traces|sensors)/v6_[\w.-]+", name):
                raise ValueError(f"无效的实验数据路径 {name}")
        elif name != f"outputs/videos/v6_{group}.mp4":
            raise ValueError(f"无效的视频路径 {name}")
        path = local(name)
        if path.exists():
            with path.open("rb") as stream:
                verify(stream, item)
        else:
            missing[name] = item
    if not missing:
        return
    if check:
        raise FileNotFoundError(f"缺少 {len(missing)} 个文件，包括 {next(iter(missing))}")

    cache = local(f".tmp/v6-release/{version}/{group}")
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, part in enumerate(data["parts"], 1):
        name = part["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
            raise ValueError(f"无效的分卷名 {name}")
        print(f"[{i}/{len(data['parts'])}] {name}", flush=True)
        path = local(f".tmp/v6-release/{version}/{group}/{name}")
        fetch(f"{RELEASE}{version}/{name}", part, path)
        parts.append(path)

    assembly = (tempfile.TemporaryFile(dir=cache) if group == "evidence"
                else install(local(next(iter(missing)))))
    with assembly as combined:
        for path in parts:
            with path.open("rb") as src:
                while block := src.read(1 << 20):
                    combined.write(block)
        combined.seek(0)
        if group == "evidence":
            # Read only named members. Never unpack arbitrary archive paths.
            with ZipFile(combined) as archive:
                for name, item in missing.items():
                    with archive.open(name) as src, install(local(name)) as tmp:
                        verify(src, item, tmp)
        else:
            verify(combined, next(iter(missing.values())))
    for path in parts:
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description="从 GitHub Releases 下载并校验 V6 仿真数据。")
    options = parser.add_mutually_exclusive_group()
    for key, groups, help_text in (
        ("all", GROUPS, "全部数据（默认）"),
        ("videos", GROUPS[:2], "两段演示视频"),
        ("arrival", ("arrival",), "单次取送视频"),
        ("relay", ("relay",), "连续取送视频"),
        ("evidence", ("evidence",), "电机轨迹和传感器数据"),
    ):
        options.add_argument("--" + key, action="store_const", dest="groups",
                             const=groups, help=help_text)
    parser.add_argument("--check", action="store_true", help="只校验本地文件，不联网")
    args = parser.parse_args()
    doc = json.loads(local("release-data.json").read_text(encoding="utf-8"))
    for group in args.groups or GROUPS:
        data = doc["groups"][group]
        restore(group, data, doc["version"], args.check)
        print(f"{group} 校验通过，共 {len(data['files'])} 个文件", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError, KeyError, BadZipFile) as error:
        sys.exit(f"操作失败，已保留原文件和已下载的分卷。{error}")
