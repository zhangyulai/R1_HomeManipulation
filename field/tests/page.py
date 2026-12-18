"""Run python -m field.tests.page from the project root after sourcing runtime.env.

Uses the installed Google Chrome in a disposable, offline headless session.
The original field.html and its media stay untouched. Only stdout is retained.
"""

from contextlib import contextmanager, suppress
import json
import os
import select
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from scripts.safety import guard, inside

# Chrome's debugging pipe uses descriptors 3 and 4, not a listening TCP port.
# Put these descriptors in place in a child, leaving the caller's pipes alone.
BRIDGE = """
import os, sys
os.dup2(0, 3)
os.dup2(1, 4)
os.dup2(2, 0)
os.dup2(2, 1)
os.execv(sys.argv[1], sys.argv[1:])
"""


@contextmanager
def chrome():
    executable = shutil.which("google-chrome")
    if not executable:
        raise RuntimeError("google-chrome is required for the offline page test")
    with TemporaryDirectory(prefix="p", dir=inside(".tmp")) as tmp:
        work = inside(tmp)
        env = os.environ.copy()
        for key in (
            "HOME",
            "XDG_RUNTIME_DIR",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_CACHE_HOME",
            "TMPDIR",
            "TEMP",
            "TMP",
        ):
            env[key] = tmp
        args = [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            BRIDGE,
            executable,
            "--headless=new",
            "--remote-debugging-pipe",
            f"--user-data-dir={work / 'profile'}",
            f"--disk-cache-dir={work / 'cache'}",
            f"--crash-dumps-dir={work / 'crashes'}",
            "--disable-background-networking",
            "--disable-sync",
            "--disable-component-update",
            "--disable-default-apps",
            "--disable-extensions",
            "--disable-client-side-phishing-detection",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            "--disable-features=OptimizationHints,MediaRouter,AutofillServerCommunication",
            "--disable-breakpad",
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            "--mute-audio",
            "--password-store=basic",
            "about:blank",
        ]
        with inside(work / "chrome.log").open("w+b") as log, subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            cwd=work,
            start_new_session=True,
        ) as process:
            pipe = DevTools(process)
            try:
                yield pipe
            except Exception:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 1200))
                print(log.read().decode(errors="replace"), file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    with suppress(Exception):
                        pipe.call("Browser.close", timeout=3)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)


class DevTools:
    """One in-flight command at a time on our own Chrome child process."""

    def __init__(self, process):
        self.incoming = process.stdout
        self.outgoing = process.stdin
        self.pending = bytearray()
        self.serial = 0
        self.loaded = set()

    def receive(self, deadline):
        while 0 not in self.pending:
            remaining = deadline - time.monotonic()
            if (
                remaining <= 0
                or not select.select([self.incoming], [], [], remaining)[0]
            ):
                raise TimeoutError("No response from the offline browser")
            chunk = os.read(self.incoming.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Headless Chrome exited unexpectedly")
            self.pending.extend(chunk)
        raw, _, self.pending = self.pending.partition(b"\0")
        item = json.loads(raw)
        method, params = item.get("method"), item.get("params", {})
        if method == "Page.lifecycleEvent" and params["name"] == "load":
            self.loaded.add(params["loaderId"])
        elif method == "Runtime.exceptionThrown":
            raise AssertionError(params["exceptionDetails"])
        elif method == "Network.requestWillBeSent":
            url = params["request"]["url"]
            if not url.startswith(("about:blank", "data:", inside(".").as_uri() + "/")):
                raise AssertionError("Unexpected external resource: " + url)
        return item

    def call(self, method, session=None, timeout=12, **options):
        self.serial += 1
        cmd = dict(id=self.serial, method=method, params=options)
        if session:
            cmd["sessionId"] = session
        self.outgoing.write(json.dumps(cmd).encode() + b"\0")
        self.outgoing.flush()
        deadline = time.monotonic() + timeout
        while True:
            item = self.receive(deadline)
            if item.get("id") != self.serial:
                continue
            if "error" in item:
                raise RuntimeError(f"{method}: {item['error']}")
            return item["result"]

    def test(self, url, width, height, mobile):
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        session = self.call("Target.attachToTarget", targetId=target, flatten=True)[
            "sessionId"
        ]
        try:
            self.call("Network.enable", session)
            self.call(
                "Network.setBlockedURLs",
                session,
                urls=["http://*", "https://*", "ftp://*", "ws://*", "wss://*"],
            )
            self.call("Runtime.enable", session)
            self.call("Page.enable", session)
            self.call("Page.setLifecycleEventsEnabled", session, enabled=True)
            self.call(
                "Emulation.setDeviceMetricsOverride",
                session,
                width=width,
                height=height,
                deviceScaleFactor=1,
                mobile=mobile,
            )
            self.call("Emulation.setTouchEmulationEnabled", session, enabled=mobile)
            self.call("Page.bringToFront", session)
            page = self.call("Page.navigate", session, url=url)
            if page.get("errorText"):
                raise RuntimeError(page["errorText"])
            deadline = time.monotonic() + 30
            while page["loaderId"] not in self.loaded:
                self.receive(deadline)
            answer = self.call(
                "Runtime.evaluate",
                session,
                timeout=120,
                expression=CHECKS,
                awaitPromise=True,
                userGesture=True,
                returnByValue=True,
            )
            if "exceptionDetails" in answer:
                raise AssertionError(answer["exceptionDetails"])
            result = answer["result"]["value"]
            if result["width"] != width:
                raise AssertionError(f"Expected width {width}, got {result['width']}")
            return result
        finally:
            with suppress(Exception):
                self.call("Target.closeTarget", targetId=target)


CHECKS = r"""(async () => {
  "use strict";
  const get = id => document.getElementById(id);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const check = (ok, message) => { if (!ok) throw Error(message); };
  const current = (node, attr) => node.getAttribute("aria-" + attr) === "true";
  const data = JSON.parse(get("stats").textContent);
  const videos = all("video");
  const main = get("film"), extra = all("#clips video");
  const result = {width: innerWidth, chapters: [], cameras: [], batches: {}, clips: []};
  const wait = async (test, label) => {
    const until = performance.now() + 15000;
    while (!test()) {
      const broken = videos.find(v => v.error);
      if (broken) throw Error(broken.src + " media error " + broken.error.code);
      check(performance.now() < until, "Timeout: " + label);
      await new Promise(resolve => setTimeout(resolve, 30));
    }
  };
  const layout = () => {
    check(document.documentElement.scrollWidth <= innerWidth + 1, "Page overflows horizontally");
    const stage = main.getBoundingClientRect();
    const zoom = get("screen").getBoundingClientRect();
    const clips = extra.map(v => v.getBoundingClientRect());
    check(stage.width > 270 && zoom.width > 140 && clips.every(b => b.width > 220), "Hidden video panel");
    check(innerWidth < 610 ? zoom.top >= stage.bottom && clips[1].top >= clips[0].bottom :
                            zoom.left >= stage.right && clips[1].left >= clips[0].right,
          "Incorrect desktop/mobile layout");
  };

  check(videos.length === 3 && extra.length === 2, "Expected one film and two clips");
  check(data.demo.legs.length === 3 && all("#legs button").length === 3, "Missing delivery chapters");
  check(data.views?.length === 4 && all("#switch button").length === 4, "Missing onboard views");
  check(get("seriesText").textContent.includes("送达") && get("recheck").textContent.includes("复算"), "Reports not loaded");
  for (const [i, key] of ["demo", "variants", "recovery"].entries()) {
    const video = videos[i];
    check(video.controls && video.src.endsWith("/v4_" + key + ".mp4"), key + " video");
    check(video.poster.endsWith("/v4_" + key + ".png"), key + " poster");
    const poster = new Image();
    poster.src = video.poster;
    await poster.decode();
    check(poster.naturalWidth > 0, key + " poster not decoded");
    video.muted = true;
  }
  layout();

  // Seek through actual page handlers. Let Chrome decode a frame before checking
  // the selected chapter, then pause to keep the crop and its timestamp stable.
  const jump = async (button, expected, index) => {
    check(button && Math.abs(Number(button.dataset.t) - expected) < .001, "Bad chapter time " + index);
    button.click();
    await wait(() => main.readyState >= 2 && !main.paused && !main.seeking &&
               Math.abs(main.currentTime - expected) < 1.5, "seek " + expected);
    main.pause();
    check(main.videoWidth === 1920 && main.videoHeight === 1080, "Main video dimensions");
    check(current(get("legs").children[index], "current"), "Active delivery " + index);
    check(all("#demoInfo strong").length === 5, "Delivery details");
    check(current(all("#chapters button").find(b => Math.abs(Number(b.dataset.t)-expected)<.001), "current"),
          "Active chapter " + expected);
  };
  for (const [i, leg] of data.demo.legs.entries()) {
    const event = state => leg.events.find(e => e.state === state).start;
    const grasp = event("PRE_GRASP"), place = event("PRE_PLACE");
    await jump(get("legs").children[i], grasp, i);
    await jump(all("#chapters button").find(b => Math.abs(Number(b.dataset.t)-place)<.001), place, i);
    result.chapters.push([leg.label, grasp, place]);
  }

  // A file: canvas may be origin-tainted. Observe the source and crop arguments
  // while forwarding each real draw, without relaxing Chrome's security rules.
  const canvas = get("zoom"), ctx2d = canvas.getContext("2d");
  const original = ctx2d.drawImage;
  let last;
  ctx2d.drawImage = function(source, ...args) {
    const value = original.call(this, source, ...args);
    last = {source, args};
    return value;
  };
  try {
    for (const [i, button] of all("#switch button").entries()) {
      last = null;
      button.click();
      const crop = data.views[i];
      check(last?.source === main && crop.every((v,j) => last.args[j] === v), "Wrong crop " + i);
      check(canvas.width === crop[2] && canvas.height === crop[3] && get("loading").hidden, "Canvas " + i);
      check(current(button, "pressed") && all('#switch [aria-pressed="true"]').length === 1, "Camera selection");
      check(get("legend").hidden === (i !== 3) && get("screen").classList.contains("map") === (i===3),
            "Map legend");
      check(canvas.getAttribute("aria-label").includes(button.textContent), "Camera description");
      result.cameras.push(button.textContent);
      layout();
    }
  } finally { ctx2d.drawImage = original; }

  const change = (id, value) => {
    get(id).value = value;
    check(get(id).value === value, "Unavailable filter " + id);
    get(id).dispatchEvent(new Event("input", {bubbles:true}));
  };
  for (const key of ["v31", "v4"]) {
    const tab = document.querySelector('#groups [data-mode="' + key + '"]');
    tab.click();
    const rows = data.batches[key];
    check(rows.length && current(tab,"pressed") && get("report").href.endsWith(key + "_evaluation.json"), key+" tab");
    const verify = (subset, start=0) => {
      const expected = subset.slice(start,start+12);
      const entries = all("#records details");
      check(entries.length===expected.length && get("none").hidden===Boolean(subset.length), key+" row count");
      check(get("matched").textContent.includes(subset.length+" / "+rows.length+" 条"), key+" totals");
      for (const [i,row] of expected.entries()) {
        check(entries[i].querySelector(".mono").textContent===String(row.seed), key+" seed order");
        check(entries[i].querySelector(".status").classList.contains("failed")===!row.success,key+" outcome");
      }
    };
    verify(rows);
    if (rows.length>12) {
      get("next").click(); verify(rows,12);
      get("prev").click(); verify(rows);
    }
    const chosen = rows.find(r => r.side && r.items[0] && Number.isInteger(r.settings?.level));
    check(chosen, key+" missing filter data");
    const level = chosen.settings.level;
    get("levels").children[level].click();
    let subset = rows.filter(r => r.settings?.level===level);
    verify(subset);
    change("target",chosen.items[0]);
    subset = subset.filter(r=>r.items.includes(chosen.items[0])); verify(subset);
    change("hand",chosen.side);
    subset = subset.filter(r=>r.side===chosen.side); verify(subset);
    change("seed",String(chosen.seed));
    verify(subset.filter(r=>String(r.seed).includes(String(chosen.seed))));
    change("seed","99999999999999999999"); verify([]);
    get("clear").click(); verify(rows);
    get("fail").click();
    const lost = rows.filter(r=>!r.success); verify(lost);
    const entry = document.querySelector("#records details");
    if (lost.length) {
      entry.querySelector("summary").click();
      check(entry.open && entry.querySelector(".reason").textContent.trim().length>4, key+" failure reason");
      layout();
    }
    get("clear").click(); verify(rows);
    result.batches[key] = {total:rows.length, failed:lost.length};
  }

  await main.play();
  for (const clip of extra) {
    clip.scrollIntoView({block:"center"});
    await clip.play();
    await wait(() => clip.currentTime>.03 && clip.readyState>=2 && !clip.paused &&
               videos.every(v=>v===clip || v.paused), clip.src);
    check(clip.videoWidth>0 && Number.isFinite(clip.duration) && clip.duration>1, clip.src+" duration");
    result.clips.push([clip.src.split("/").pop(), clip.duration]);
  }
  extra[1].pause();
  check(Math.abs(main.duration-data.demo.duration_s)<.1,"Main film duration differs from report");
  result.duration = main.duration;
  return result;
})()"""


def main():
    guard()
    page = inside("field.html")
    files = [page] + [
        inside(f"outputs/{folder}/v4_{name}.{suffix}")
        for name in ("demo", "variants", "recovery")
        for folder, suffix in (("images", "png"), ("videos", "mp4"))
    ]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    with chrome() as browser:
        for key, width, height in [("desktop", 1440, 960), ("mobile", 390, 844)]:
            result = browser.test(page.as_uri(), width, height, key == "mobile")
            print(key, "PASS", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
