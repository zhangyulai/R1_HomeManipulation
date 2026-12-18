"""Seed pip from an official wheel within the project venv."""

import json, sys, hashlib, urllib.request, os, zipfile
from pathlib import Path

root = Path.cwd().resolve()
assert root == Path(os.environ["PROJECT_ROOT"]) and Path(sys.prefix).resolve() == root / ".venv"
if __name__ == "__main__":
    base = root / ".venv/lib/python3.10/site-packages"
    assert base.resolve() == base
    info = json.load(urllib.request.urlopen("https://pypi.org/pypi/pip/25.3/json", timeout=25))
    meta = next(it for it in info["urls"] if it["filename"].endswith("py3-none-any.whl"))
    data = urllib.request.urlopen(meta["url"], timeout=40).read()
    assert hashlib.sha256(data).hexdigest() == meta["digests"]["sha256"]
    import io

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for f in z.namelist():
            target = base / f
            if not target.resolve().is_relative_to(base) or target.is_symlink() or target.is_file():
                raise ValueError(f)
        z.extractall(base)
