#!/usr/bin/env python3
"""The 4:3 hero clips: camera walls and the explainer, from the board's own output.

Every camera picture is the source clip with the app's scene drawn on it: the board's track
log for that clip (from the run that wrote results/wall/<run>/<scene>.mp4) replayed through
scene.py, the code the board runs, frame by frame in step with the video, and drawn with
the studio brand's fine.Overlay (brand_v4.py, v4). The dashboard strip under the wall (each
camera's counts, the event feed) comes from the same replay. Nothing is drawn that the app
didn't compute.

    # a 2x2 wall with a dashboard strip, 1440x1080, any four scenes
    python3 scripts/render_hero.py wall --run A --scenes queue,waiting-room,store-door,terminal \\
        --out media/wall_a.mp4
    # the same wall in the feed shapes too: media/wall_a_4x5.mp4 and _9x16.mp4
    python3 scripts/render_hero.py wall --run A --out media/wall_a.mp4 --shapes 4x5,9x16
    # one frame of the wall for the README
    python3 scripts/render_hero.py still --run A --at 7 --out images/src/wall.jpg
    # the explainer: one scene and its file at a time, then the wall, then the diagram
    python3 scripts/render_hero.py explainer --run A --out media/explainer.mp4

Inputs per scene: test-data/<scene>/clip.mp4 (the clip the board ran) and
results/wall/<run>/<scene>_tracks.jsonl (its track log from one run of the four scenes at
once, scripts/wall_run.sh). WINDOWS sets where each clip begins.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from replay import load_frames  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402
from shapes import SAFE, SIZES, BugShade, Encoder, bg_canvas, bug, show_safe  # noqa: E402
import brand_v4 as B  # noqa: E402
from hud import clock_text  # noqa: E402

W, H, FPS = 1440, 1080, 30
FONT = os.path.join(ROOT, "assets", "fonts", "Montserrat-{}.ttf")

# Brand v4 tokens (the studio's brand/tokens.py through brand_v4.py), RGB
BG = B.INK
PANEL = B.PETROL
LINE = B.LINE
TEXT = B.TEXT
TEXT_2 = B.TEXT_2
ACCENT = B.ACCENT             # copper: one key phrase per frame (the reader's file, "Counts out over MQTT")
HAZE = B.HAZE                 # a calm marker (a camera with nothing to flag, an event)
WARN = B.WARN
TILE = (960, 540)             # the overlay is drawn at this size for a wall tile, then scaled down
TILE_S = 0.85                 # its stroke scale there, so labels still read on a 720 px tile

# Where each clip starts in its file (s): the stretch with something happening.
WINDOWS = {"queue": 5.0, "waiting-room": 8.0, "gate": 4.0, "door": 30.0, "terminal": 4.0,
           "concourse": 10.0, "store-door": 10.5}
CLOCK0 = 8 * 3600 + 42 * 60      # the strip's clock starts at 08:42:00


def streams_held() -> int:
    """Most 1080p streams whose slowest held 30 FPS while all of them ran, on both NPU cores with
    our overlay, in every run of the newest day of results/bench_log.csv (the same rule as explain.py streams)."""
    import csv
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "bench_log.csv")))
            if r["overlay"] == "hud"]
    newest = max(r["date"] for r in rows)
    worst = {}
    for r in rows:
        if r["date"] == newest and r["npu_cores"] == "2" and r["all_min_fps"]:
            n = int(r["streams"])
            worst[n] = min(worst.get(n, 1e9), float(r["all_min_fps"]))
    return max(n for n, fps in worst.items() if fps >= 30)


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT.format(weight), size)


def mss(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


# --------------------------------------------------------------------------- sources
class Source:
    """One scene: the board's annotated video, and its scene state at any video time."""

    def __init__(self, scene: str, run: str, start: float | None = None):
        self.scene = scene
        self.cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{scene}.yaml"))
        self.cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", scene, "clip.mp4"))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.start = WINDOWS.get(scene, 0.0) if start is None else start
        self.idx = -1
        self.frame = None
        # Replay the track log once; keep each frame's status and the events so far.
        log = os.path.join(ROOT, "results", "wall", run, f"{scene}_tracks.jsonl")
        mon = PeopleMonitor(self.cfg)
        self.times, self.status, self.events, self.scenes = [], [], [], []
        for t, fr in load_frames(log):
            for e in mon.update(t, fr):
                self.events.append(e)
            self.times.append(t)
            self.status.append(mon.status())
            self.scenes.append(mon.scene())
        self.cache: dict = {}
        self.t0 = self.times[0] if self.times else 0.0

    @property
    def duration(self) -> float:
        return self.n / self.fps - self.start

    def at(self, t: float, size: tuple[int, int] | None = None) -> tuple[np.ndarray, dict, list[dict]]:
        """Frame (BGR, the app's scene drawn on it), status and events up to clip time `t`
        after the window start. Holds the last frame of the run once the clip ends.
        size: the frame is for a picture this big (a wall tile is drawn at TILE)."""
        # the board's run ended two frames before the clip (encoder EOS): hold its last frame
        vt = min(self.start + t, (self.n - 3) / self.fps)
        want = int(vt * self.fps)
        if want < self.idx or self.frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            self.idx = want - 1
        while self.idx < want:
            ok, f = self.cap.read()
            if not ok:
                break
            self.frame, self.idx = f, self.idx + 1
        st = vt + self.t0          # IMSDK's first timestamp is 2 or 3 frames, not 0
        k = max(0, np.searchsorted(self.times, st, side="right") - 1)
        evs = [e for e in self.events if e["t"] <= st]
        return self.drawn(k, vt, size), self.status[k] if self.status else {}, evs

    def drawn(self, k: int, vt: float, size) -> np.ndarray | None:
        """The current frame with scene k drawn on it, cached per frame and size."""
        if self.frame is None:
            return None
        big = size is not None and size[0] >= 1200
        key = (self.idx, k, size if big else TILE)
        if key not in self.cache:
            self.cache = {kk: v for kk, v in self.cache.items() if kk[0] == self.idx}
            if big:
                img = cv2.resize(self.frame, size, interpolation=cv2.INTER_AREA)
                s = None
            else:
                img = cv2.resize(self.frame, TILE, interpolation=cv2.INTER_AREA)
                s = TILE_S
            pic = B.draw_scene(B.bgr_to_pil(img), self.scenes[k], self.cfg.camera, clock_text(vt), s=s)
            self.cache[key] = B.pil_to_bgr(pic)
        return self.cache[key]


# --------------------------------------------------------------------------- drawing
def paste(canvas: Image.Image, bgr: np.ndarray, box: tuple[int, int, int, int]) -> None:
    x, y, w, h = box
    img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    canvas.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (x, y))


def summary(src: Source, st: dict) -> tuple[str, tuple]:
    """One line per camera for the strip: its main numbers, colored by state."""
    parts, color = [], HAZE
    for z in src.cfg.zones:
        zs = st.get("zones", {}).get(z.name, {})
        parts.append(f"{z.label or z.name} {zs.get('count', 0)}")
        if z.wait:
            w = zs.get("wait_s")
            parts.append(f"wait {'-' if w is None else mss(w)}")
        if z.dwell_limit_s is not None and zs.get("over_limit", 0):
            parts.append(f"over {mss(z.dwell_limit_s)}: {zs['over_limit']}")
            color = WARN
    for ln in src.cfg.lines:
        ls = st.get("lines", {}).get(ln.name, {})
        parts.append(f"{ln.label or ln.name} in {ls.get('in', 0)} · out {ls.get('out', 0)}")
    return "  ·  ".join(parts), color


def event_text(e: dict, cfgs: dict) -> tuple[str, tuple] | None:
    """Neutral wording for the feed; None for events too small to show."""
    k = e["event"]
    if k == "line_cross":
        return f"1 {e['direction']} at {e['line']}", TEXT
    if k == "tailgate":
        return "Two through together", WARN
    if k == "dwell_over":
        return f"stay passed {mss(e['limit_s'])} at {e['zone']}", WARN
    if k == "over_capacity":
        return f"{e.get('zone', e.get('line'))} above {e['capacity']}", WARN
    if k == "zone_exit":
        z = next((z for z in cfgs[e["scene"]].zones if z.name == e["zone"]), None)
        if z is not None and z.wait and e["stay_s"] >= z.min_stay_s:
            return f"left the queue after {mss(e['stay_s'])}", TEXT
    return None


def strip(canvas: Image.Image, y0: int, sources: list[Source], states: list[dict],
          events: list[tuple[float, str, str, tuple]], t: float) -> None:
    d = ImageDraw.Draw(canvas)
    pad, gap = 16, 12
    cols = [(pad, 560), (pad + 560 + gap, 520), (pad + 560 + 520 + 2 * gap, W - pad - (pad + 560 + 520 + 2 * gap))]
    titles = ["Cameras", "Events", "On the board"]
    f_t, f_r, f_b = font("Bold", 22), font("SemiBold", 18), font("Bold", 18)
    for (x, w), title in zip(cols, titles):
        d.rectangle([x, y0 + pad, x + w, H - pad], fill=PANEL, outline=LINE, width=2)
        d.text((x + 16, y0 + pad + 12), title, font=f_t, fill=TEXT)
    clock = CLOCK0 + int(t)
    d.text((cols[0][0] + cols[0][1] - 16, y0 + pad + 14),
           f"{clock // 3600:02d}:{clock // 60 % 60:02d}:{clock % 60:02d}",
           font=f_r, fill=TEXT_2, anchor="ra")
    # cameras
    yy = y0 + pad + 52
    for src, st in zip(sources, states):
        text, color = summary(src, st)
        d.rectangle([cols[0][0] + 16, yy + 5, cols[0][0] + 26, yy + 15], fill=color)
        d.text((cols[0][0] + 36, yy), src.cfg.camera, font=f_b, fill=TEXT)
        d.text((cols[0][0] + 120, yy), text, font=f_r, fill=TEXT_2)
        yy += 42
    # events, newest first
    yy = y0 + pad + 52
    for et, cam, text, color in events[:5]:
        c = CLOCK0 + int(et)
        d.rectangle([cols[1][0] + 16, yy + 2, cols[1][0] + 20, yy + 20], fill=color if color != TEXT else HAZE)
        d.text((cols[1][0] + 30, yy), f"{c // 3600:02d}:{c // 60 % 60:02d}:{c % 60:02d}",
               font=f_r, fill=TEXT_2)
        d.text((cols[1][0] + 130, yy), cam, font=f_b, fill=TEXT)
        d.text((cols[1][0] + 210, yy), text, font=f_r, fill=color if color != TEXT else TEXT)
        yy += 34
    # the board: what runs where, and the measured headroom (results/bench/README.md)
    x = cols[2][0] + 16
    lines = [("Dragonwing IQ-9075", TEXT, f_b), (f"{len(sources)} streams at once here", TEXT_2, f_r),
             (f"Room for {streams_held()} at 1080p,", TEXT_2, f_r), ("30+ FPS each", TEXT_2, f_r),
             ("Counts out over MQTT", ACCENT, f_r)]
    yy = y0 + pad + 52
    for text, color, f in lines:
        d.text((x, yy), text, font=f, fill=color)
        yy += 34


def wall_frame(sources: list[Source], t: float, feed: list) -> Image.Image:
    canvas = bg_canvas((W, H))
    tw, th = W // 2, 405
    states = []
    for i, src in enumerate(sources):
        frame, st, evs = src.at(t, (tw, th))
        if frame is not None:
            paste(canvas, frame, ((i % 2) * tw, (i // 2) * th, tw, th))
        states.append(st)
    d = ImageDraw.Draw(canvas)
    d.line([tw, 0, tw, 2 * th], fill=BG, width=4)
    d.line([0, th, W, th], fill=BG, width=4)
    strip(canvas, 2 * th, sources, states, feed_at(feed, t), t)
    return canvas


def stacked_panels(canvas, x, y, w, sources, states, events, t, k=1.0) -> int:
    """The strip's three panels one above the other, for the tall shapes."""
    d = ImageDraw.Draw(canvas)
    f_t, f_r, f_b = font("Bold", int(22 * k)), font("SemiBold", int(18 * k)), font("Bold", int(18 * k))
    head, row = int(52 * k), int(40 * k)

    def panel(y0, rows, title):
        h = head + rows * row + int(10 * k)
        d.rectangle([x, y0, x + w, y0 + h], fill=PANEL, outline=LINE, width=2)
        d.text((x + 16, y0 + int(12 * k)), title, font=f_t, fill=TEXT)
        return h
    yy = y
    h = panel(yy, len(sources), "Cameras")
    clock = CLOCK0 + int(t)
    d.text((x + w - 16, yy + int(14 * k)), f"{clock // 3600:02d}:{clock // 60 % 60:02d}:{clock % 60:02d}",
           font=f_r, fill=TEXT_2, anchor="ra")
    ry = yy + head
    for src, st in zip(sources, states):
        text, color = summary(src, st)
        d.rectangle([x + 16, ry + int(5 * k), x + 16 + int(10 * k), ry + int(15 * k)], fill=color)
        d.text((x + 16 + int(20 * k), ry), src.cfg.camera, font=f_b, fill=TEXT)
        d.text((x + 16 + int(104 * k), ry), text, font=f_r, fill=TEXT_2)
        ry += row
    yy += h + 12
    n_ev = 4
    h = panel(yy, n_ev, "Events")
    ry = yy + head
    for et, cam, text, color in events[:n_ev]:
        c = CLOCK0 + int(et)
        d.rectangle([x + 16, ry + 2, x + 20, ry + int(20 * k)], fill=color if color != TEXT else HAZE)
        d.text((x + 30, ry), f"{c // 3600:02d}:{c // 60 % 60:02d}:{c % 60:02d}", font=f_r, fill=TEXT_2)
        d.text((x + 30 + int(100 * k), ry), cam, font=f_b, fill=TEXT)
        d.text((x + 30 + int(180 * k), ry), text, font=f_r, fill=color)
        ry += row
    yy += h + 12
    h = panel(yy, 2, "On the board")
    ry = yy + head
    d.text((x + 16, ry), "Dragonwing IQ-9075", font=f_b, fill=TEXT)
    d.text((x + 16 + d.textlength("Dragonwing IQ-9075   ", font=f_b), ry),
           f"{len(sources)} streams at once here", font=f_r, fill=TEXT_2)
    ry += row
    d.text((x + 16, ry), f"Room for {streams_held()} at 1080p, 30+ FPS each", font=f_r, fill=TEXT_2)
    d.text((x + w - 16 - int(70 * k), ry), "Counts out over MQTT", font=f_r, fill=ACCENT,
           anchor="ra")                         # clear of the corner mark
    return yy + h - y


def wall_shaped(shape: str, sources: list[Source], t: float, feed: list) -> Image.Image:
    """4:5 and 9:16: the four cameras 2x2 on top, the strip's panels stacked below; on
    9:16 everything inside the safe zone."""
    SW, SH = SIZES[shape]
    canvas = bg_canvas((SW, SH))
    if shape == "4x5":
        x, y, w, k = 0, 0, SW, 1.2
    else:
        x1, y1, x2, _ = SAFE
        x, y, w, k = x1, y1, x2 - x1, 1.25
    tw, th = w // 2, int(round(w / 2 * 9 / 16))
    states = []
    for i, src in enumerate(sources):
        frame, st, _ = src.at(t, (tw, th))
        if frame is not None:
            paste(canvas, frame, (x + (i % 2) * tw, y + (i // 2) * th, tw, th))
        states.append(st)
    d = ImageDraw.Draw(canvas)
    d.line([x + tw, y, x + tw, y + 2 * th], fill=BG, width=4)
    d.line([x, y + th, x + w, y + th], fill=BG, width=4)
    px = 16 if shape == "4x5" else x
    stacked_panels(canvas, px, y + 2 * th + 16, (SW - 32) if shape == "4x5" else w,
                   sources, states, feed_at(feed, t), t, k)
    return canvas


def build_feed(sources: list[Source]) -> list[tuple[float, str, str, tuple]]:
    """Every source's events on one timeline (seconds since the wall started)."""
    cfgs = {s.scene: s.cfg for s in sources}
    feed = []
    for s in sources:
        for e in s.events:
            tt = e["t"] - s.start
            if tt < 0:
                continue
            te = event_text(e, cfgs)
            if te:
                feed.append((tt, s.cfg.camera, te[0], te[1]))
    return sorted(feed)


def feed_at(feed, t):
    return [f for f in reversed(feed) if f[0] <= t]


def caption(canvas: Image.Image, text: str, y: int = 22) -> None:
    d = ImageDraw.Draw(canvas)
    d.text((W // 2, y), text, font=font("ExtraBold", 44), fill=TEXT, anchor="ma")


def yaml_card(canvas: Image.Image, y0: int, scene: str, keys: list[str]) -> None:
    """The scene file's key lines under the video: what changes from scene to scene."""
    d = ImageDraw.Draw(canvas)
    d.rectangle([16, y0, W - 16, H - 16], fill=PANEL, outline=LINE, width=2)
    name = f"configs/{scene}.yaml"               # the reader's file: copper, with a copper rule as long as the name
    fb = font("Bold", 22)
    d.text((40, y0 + 14), name, font=fb, fill=ACCENT)
    d.rectangle([40, y0 + 44, 40 + d.textlength(name, font=fb), y0 + 45], fill=ACCENT)
    lines = [ln for ln in open(os.path.join(ROOT, "configs", f"{scene}.yaml"))
             if any(ln.strip().startswith(k) for k in keys)]
    f = font("SemiBold", 21)
    rows = []
    for ln in lines[:4]:
        key, _, val = ln.split("#")[0].rstrip().partition(":")
        rows.append((key.strip() + ":", val.strip()))
    # two columns of two lines; the second starts clear of the first's longest line (a polygon)
    col2 = max(700, 40 + max((d.textlength(f"{k} {v}", font=f) for k, v in rows[:2]), default=0) + 56)
    for i, (key, val) in enumerate(rows):
        x = 40 if i < 2 else col2
        yy = y0 + 52 + (i % 2) * 32
        d.text((x, yy), key, font=f, fill=TEXT_2)
        d.text((x + d.textlength(key + " ", font=f), yy), val, font=f, fill=TEXT)


# --------------------------------------------------------------------------- output
class Writer:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.p = subprocess.Popen(
            [os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", os.environ.get("X264_THREADS", "4"), "-crf", "18",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        self.last = None
        self.shade = BugShade()

    def write(self, img: Image.Image, mark: bool = True) -> None:
        """mark: the corner mark; False for a frame that has its own (the diagram)."""
        self.last = img
        # every frame here has a brand ground in its bottom-right corner (the dashboard, the
        # scene file's panel): the mark in bone, not the bug
        self.p.stdin.write((bug(img.copy(), "4x3", ground=True) if mark else img).tobytes())

    def fade(self, to: Image.Image, seconds: float = 0.4, mark: bool = True) -> None:
        if self.last is None:
            return
        n, last = int(seconds * FPS), self.last
        for i in range(1, n + 1):
            self.write(Image.blend(last, to, i / (n + 1)), mark)

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


def render_wall(run: str, scenes: list[str], seconds: float, out: str,
                shapes: list[str] | None = None, stills: str | None = None) -> None:
    """The 4:3 wall to `out`; with `shapes`, also <out stem>_4x5.mp4 and _9x16.mp4."""
    sources = [Source(s, run) for s in scenes]
    feed = build_feed(sources)
    w = Writer(out)
    stem = os.path.splitext(out)[0]
    extra = {s: Encoder(f"{stem}_{s}.mp4", SIZES[s]) for s in (shapes or []) if s != "4x3"}
    shades = {s: BugShade() for s in extra}
    n = int(seconds * FPS)
    for i in range(n):
        w.write(wall_frame(sources, i / FPS, feed))
        for s, e in extra.items():
            fr = wall_shaped(s, sources, i / FPS, feed)
            fr = bug(fr, s, ground=True)
            e.write(fr)
            if stills and i == int(n * 0.66):
                os.makedirs(stills, exist_ok=True)
                (show_safe(fr) if s == "9x16" else fr).save(os.path.join(stills, f"wall_{s}.png"))
    w.close()
    for e in extra.values():
        e.close()


EXPLAIN = [  # scene, caption, where the clip starts (s), how long, the YAML keys to show
    ("queue", "A queue camera counts the people in the front lanes", 5.0, 6.0,
     ["- name", "polygon", "wait:", "min_stay_s"]),
    ("waiting-room", "Another camera, another file: people in the seats", 16.0, 6.0,
     ["- name", "polygon", "capacity", "dwell_limit_s"]),
    ("store-door", "A line counts people in and out of a door", 12.5, 6.5,
     ["- name", "a:", "b:", "in_dir"]),
]


def render_explainer(run: str, out: str, wall_scenes: list[str]) -> None:
    w = Writer(out)
    vy, vh = 96, 810
    for scene, text, start, secs, keys in EXPLAIN:
        src = Source(scene, run, start)
        first = True
        for i in range(int(secs * FPS)):
            canvas = bg_canvas((W, H))
            caption(canvas, text)
            frame, _, _ = src.at(i / FPS, (W, vh))
            if frame is not None:
                paste(canvas, frame, (0, vy, W, vh))
            yaml_card(canvas, vy + vh + 12, scene, keys)
            if first:
                w.fade(canvas)
                first = False
            w.write(canvas)
    # every camera at once
    sources = [Source(s, run) for s in wall_scenes]
    feed = build_feed(sources)
    first = True
    for i in range(int(9 * FPS)):
        canvas = wall_frame(sources, i / FPS, feed)
        if first:
            w.fade(canvas)
            first = False
        w.write(canvas)
    # the engine
    diag = Image.open(os.path.join(ROOT, "images", "how-it-works.png")).convert("RGB").resize((W, H))
    w.fade(diag, 0.6, mark=False)          # the diagram carries its own mark
    for _ in range(int(5 * FPS)):
        w.write(diag, mark=False)
    w.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["wall", "explainer", "still"])
    ap.add_argument("--run", default="A", help="which wall run in results/wall/ to use")
    ap.add_argument("--scenes", default="queue,waiting-room,store-door,terminal",
                    help="four scenes for the wall, in reading order")
    ap.add_argument("--seconds", type=float, default=12.0, help="wall length")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default="", help="wall only: also these shapes, e.g. 4x5,9x16")
    ap.add_argument("--stills", help="wall only: folder for one PNG per extra shape")
    ap.add_argument("--at", type=float, default=7.0, help="still only: the wall's time (s)")
    a = ap.parse_args()
    scenes = a.scenes.split(",")
    if a.kind == "still":                 # one frame of the wall, for the diagram (images/src/wall.jpg)
        sources = [Source(s, a.run) for s in scenes]
        im = wall_frame(sources, a.at, build_feed(sources))
        bug(im, "4x3", ground=True).save(a.out, quality=90)
    elif a.kind == "wall":
        render_wall(a.run, scenes, a.seconds, a.out,
                    [x for x in a.shapes.split(",") if x], a.stills)
    else:
        render_explainer(a.run, a.out, scenes)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
