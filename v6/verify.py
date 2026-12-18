"""Reconcile the committed reset plan, raw episodes, audit logs and published files."""

from argparse import ArgumentParser
from scripts.safety import guard, inside, ROOT
from v54.media import probe
from .house import path, digest, require, clean, canonical, write, read_json
from . import inspect, page, audit, film, marathon, retest, relay_interrupt, report
from .page import get
from .provenance import review as migration_review

# Pin the original evidence before any document or layout changes.
ORIGINAL_SHA256 = "e3b6f69564e5bc9f93bba7f84abf1c499ea31b99b39f4659864c05606c490944"


def check_video(label, episode, decode=False):
    evidence = get(label + "_video")
    source = get(episode)
    target = inside("outputs/videos/v6_" + label + ".mp4")
    image = inside("outputs/images/v6_" + label + ".png")
    require(
        source["success"]
        and evidence["ok"]
        and evidence["file"] == target.name
        and evidence["sha256"] == digest(target)
        and digest(image) == evidence["still_sha256"],
        label + " video",
    )
    n = evidence["frames"]
    require(
        evidence["synchronized_views"] == 4
        and [it["camera"] for it in evidence["insets"]]
        == ["head_camera", "left_wrist_camera", "right_wrist_camera"],
        "camera set",
    )
    require(
        evidence["start_s"] == 0
        and abs(evidence["end_s"] - source["duration_s"]) < 1.0e-6
        and n == round(source["duration_s"] * 30) + 1,
        "clock",
    )
    meta = evidence["probe"]
    require(
        meta["continuous"]
        and meta["frames"] == n
        and meta["fps"] == 30
        and [meta["width"], meta["height"]] == [1920, 1080]
        and meta["codec"] == "h264",
        "invalid stream",
    )
    end = 0
    for part in evidence["segments"]:
        require(
            part["first"] == end
            and part["frames"] > 0
            and part["stop"] == end + part["frames"],
            "lost or duplicate frames",
        )
        end = part["stop"]
    require(
        end == n and len(evidence["cycles"]) == len(source["legs"]), "clip sequence"
    )
    if label == "arrival":
        for k, v in film.sources("v6_arrival").items():
            require(evidence[k] == digest(v), "changed " + str(v))
    else:
        require(
            evidence["inputs"] == marathon.inputs() and evidence["speed"] == 1,
            "changed marathon",
        )
    if decode:
        print("Decoding", label, n, flush=True)
        require(probe(target) == meta, "decoded frame or clock mismatch")
    return dict(
        frames=n,
        sha256=evidence["sha256"],
        probe=meta,
        proof=digest(path(label + "_video")),
    )


def check_transfer(name):
    episode = get(name)
    from . import relay, newrelay

    module = newrelay if name.startswith("newrelay") else relay
    require(
        episode["source"] == module.signature()
        and episode["plan"] == digest(path(name.split("_")[0] + "_plan")),
        "changed controller",
    )
    ev = get(name + "_verify")
    raw = ev["replay"]
    require(
        episode["success"]
        and episode["completed"] == ev["completed"] == 20
        and ev["report"] == digest(path(name))
        and ev["trace"]
        == episode["trace_sha256"]
        == digest("outputs/traces/" + episode["trace"]),
        "incomplete transfer",
    )
    require(
        ev["order"] == episode["order"] == get("relay_plan")["transfers"]
        and ev["plan"] == episode["plan"],
        "order",
    )
    require(
        all(digest(k) == v for k, v in ev["dependencies"].items()),
        "replay dependencies",
    )
    require(
        ev["verifier"] == digest("v6/" + name.split("_")[0] + "_verify.py"),
        "replay program",
    )
    require(
        raw["steps"] == episode["steps"] == round(episode["duration_s"] * 500)
        and raw["identical_states"] == raw["steps"] // 10 + 1
        and raw["close_samples"] == raw["release_samples"] == 6000,
        "physical clock",
    )
    ok = not any(
        raw[k] for k in ["close_support_gaps", "release_table_gaps", "all_support_gaps"]
    )
    require(ok == ev["continuous_support_500hz"], "support")
    return dict(
        physical_steps=raw["steps"],
        checked=raw["identical_states"],
        strict=ev["ok"],
        continuous=ok,
        settling=len(raw["startup_settling_steps"]),
        after_settling=len(raw["all_support_gaps"]),
        verify=digest(path(name + "_verify")),
    )


def verify(decode=False):
    guard()
    require(digest(path("verify_original")) == ORIGINAL_SHA256, "original seal changed")
    baseline = get("verify_original")
    migration = migration_review()
    review = inspect.collect()
    base = review["base"]
    marks = report.marks(base)
    again = retest.review()
    arrival = get("arrival_audit")
    require(
        arrival["ok"]
        and arrival["images"]["ok"]
        and arrival["inputs"] == audit.sources("arrival")
        and arrival["steps"] == get("arrival")["steps"]
        and arrival["identical_states"] == arrival["steps"] // 10 + 1,
        "arrival replay",
    )
    require(
        get("arrival")["legs"][0]["side"] == "right"
        and not get("arrival")["initial_cells"],
        "cold right-hand delivery",
    )
    original = get("relay_interrupted")
    prefix = get("relay_prefix")
    require(
        prefix == relay_interrupt.compare("repeat")
        and prefix["equal"]
        and original["prefix_sha256"] == digest("outputs/traces/" + original["file"])
        and original["log_sha256"] == digest("outputs/reports/" + original["log"]),
        "interruption evidence",
    )
    trials = ["relay_repeat", "newrelay_main"]
    series = {task: check_transfer(task) for task in trials}
    require(get("newrelay_main_verify")["zero_prior"], "new apartment prior")
    from . import crowd_verify, clutter_verify

    require(crowd_verify.check() == get("crowd_verify"), "blocked aisle")
    require(clutter_verify.check() == get("clutter_verify"), "visual recall")
    require(report.overview() == get("overview"), "stale overview")
    for book, section in report.books().items():
        text = inside(book).read_text()
        require(text == report.document(text, section), "outdated " + book)
    html, data = page.build()
    require(
        html == inside("v6.html").read_text()
        and data == inside("outputs/reports/v6_trials.csv").read_bytes(),
        "review page",
    )
    movies = {
        k: check_video(k, r, decode)
        for k, r in [("arrival", "arrival"), ("relay", "relay_repeat")]
    }
    keys = [
        "README.md",
        "PROGRESS.md",
        "scripts/run_v6.sh",
        "scripts/package_v6.py",
        "runtime.env",
        "requirements.txt",
        "v6/manifest.json",
        "outputs/reports/v6_verify_original.json",
    ]
    keys.extend(
        k.relative_to(ROOT).as_posix()
        for loc, pattern in [
            ("v6", "*.py"),
            ("v6", "*.html"),
            ("outputs/reports", "v6_*.html"),
        ]
        for k in sorted(inside(loc).glob(pattern))
    )
    result = clean(
        dict(
            verified=True,
            provenance=migration,
            meaning="Evidence and archived summaries agree. Thresholds below are separate.",
            thresholds=marks,
            all_primary_thresholds=all(marks.values()),
            review=review,
            retests=again,
            continuous_runs=series,
            interrupted_prefix=prefix,
            arrival=get("arrival_audit")["images"],
            crowd=digest(path("crowd_verify")),
            clutter=digest(path("clutter_verify")),
            videos=movies,
            page=digest("v6.html"),
            spreadsheet=digest("outputs/reports/v6_trials.csv"),
            files={k: digest(k) for k in keys},
        )
    )
    # The packaging and publication metadata are regenerated. All measured
    # outcomes, replay evidence, recordings and the trial sheet must agree.
    for key in (
        "verified",
        "thresholds",
        "all_primary_thresholds",
        "review",
        "retests",
        "continuous_runs",
        "interrupted_prefix",
        "arrival",
        "crowd",
        "clutter",
        "videos",
        "spreadsheet",
    ):
        require(result[key] == baseline[key], "changed V6 evidence: " + key)
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--decode", action="store_true")
    arg = p.parse_args()
    result = verify(arg.decode)
    f = path("verify")
    if not f.exists():
        require(arg.decode, "first seal needs --decode")
        write(f, result)
    require(read_json(f) == result, "different release")
    print("Evidence verified", result["thresholds"], result["continuous_runs"])
