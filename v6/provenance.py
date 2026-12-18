"""Reconcile original trial inputs with the V6-only release, without reseeding trials."""

from scripts.check_media import digest, read_json, require
from scripts.safety import ROOT, inside

MANIFEST = "v6/manifest.json"
PLANS = ("protocol", "clutter_plan", "crowd_plan")


def _check():
    index = read_json(MANIFEST)
    live = index["files"]
    for key, sha in live.items():
        require(digest(key) == sha, "changed V6 file: " + key)
    documents = {}
    frozen = {}
    for name in PLANS:
        path = "outputs/reports/v6_" + name + ".json"
        require(digest(path) == index["plans"][name], "modified record: " + name)
        doc = documents[name] = read_json(path)
        for key, sha in doc.get("sources", doc.get("code")).items():
            require(frozen.setdefault(key, sha) == sha, "conflicting evidence: " + key)
    retired, changed = [], {}
    for key, original in sorted(frozen.items()):
        current = inside(key)
        actual = current.relative_to(ROOT).as_posix()
        if not current.exists():
            retired.append(key)
        else:
            require(actual in live, "missing source hash: " + key)
            if live[actual] != original:
                changed[key] = {"original": original, "current": live[actual]}
    require(retired == index["retired"], "unexpected source removal or restoration")
    require(changed == index["updated"], "source changes differ from the release")
    return documents, {
        "manifest": digest(MANIFEST),
        "original_records": index["plans"],
        "release_files_checked": len(live),
        "unchanged_original_inputs": len(frozen) - len(retired) - len(changed),
        "retired_source_files": len(retired),
        "updated_source_files": sorted(changed),
    }


def validate(name):
    return _check()[0][name]


def review():
    return _check()[1]
