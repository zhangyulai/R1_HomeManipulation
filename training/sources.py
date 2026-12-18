"""Pin and inspect a small, non-executed subset of relevant repositories."""

from concurrent.futures import ThreadPoolExecutor
import subprocess, os, json, sys, hashlib, urllib.request, urllib.parse
from pathlib import Path

ROOT = Path(os.environ["PROJECT_ROOT"])
assert Path.cwd().resolve() == ROOT and ROOT.name == "R1_HomeManipulation"

REPOS = {
    "mjlab": "unitreerobotics/unitree_rl_mjlab",
    "handoff": "lzyang2000/HANDOFF",
    "mugs": "Renforce-Dynamics/MuGS",
    "discoverse": "discoverse-dev/DISCOVERSE",
    "walk": "Syszhao/Unitree_R1_WALK",
}


def path(p):
    d = ROOT / "third_party" / p
    if (
        ".." in d.parts
        or not d.is_relative_to(ROOT / "third_party")
        or d.resolve() != d
        or (d.is_file() and d.stat().st_nlink > 1)
    ):
        raise ValueError(d)
    return d


def fetch(url):
    with urllib.request.urlopen(url, timeout=20) as f:
        return f.read(6_000_000)


def info(key):
    try:
        repo = REPOS[key]
        base = path(key)
        if not base.exists():
            subprocess.run(
                [
                    "git",
                    "-c",
                    "http.version=HTTP/1.1",
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    "--depth",
                    "1",
                    "--no-tags",
                    "https://github.com/" + repo + ".git",
                    str(base),
                ],
                check=True,
                timeout=55,
            )

        def git(*args):
            return subprocess.check_output(["git", "-C", str(base), *args], text=True).strip()

        data = dict(sha=git("rev-parse", "HEAD"))
        tree = {
            line.split("\t", 1)[1]: line.split("\t", 1)[0].split()[2]
            for line in git("ls-tree", "-r", "HEAD").splitlines()
            if " blob " in line
        }
        path(key + "/files.json").write_text(
            json.dumps(dict(repo=repo, commit=data["sha"], tree=tree), indent=2)
        )
        print(key, data["sha"], len(tree))
    except Exception as ex:
        print(key, ex)


def load(name):
    try:
        key, file = name.split("/", 1)
        d = json.loads(path(key + "/files.json").read_text())
        if file not in d["tree"]:
            raise ValueError(file)
        url = (
            "https://raw.githubusercontent.com/"
            + d["repo"]
            + "/"
            + d["commit"]
            + "/"
            + urllib.parse.quote(file)
        )
        data = fetch(url)
        digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
        if digest != d["tree"][file]:
            raise ValueError("hash mismatch")
        p = path(name)
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists():
            p.write_bytes(data)
        elif p.read_bytes() != data:
            raise ValueError("local change preserved")
        print(name, len(data))
    except Exception as ex:
        print(name, ex)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        if len(sys.argv) == 1:
            list(pool.map(info, REPOS))
        else:
            list(pool.map(load, sys.argv[1:]))
