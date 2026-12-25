#!/usr/bin/env python3
"""The README's explainer pictures, from the board's own track logs.

    # four numbered panels, 4:3: find the people, follow each one, feet against the
    # line, the count; MP4 for video, GIF for the README
    python3 scripts/explain.py pipeline --scene store-door --start 10.8 --end 19.6 \\
        --out media/pipeline.mp4 --gif images/pipeline.gif --gif-width 720 --gif-fps 8
    # MOT17: a crossing the app found and crossings it missed, beside each other
    python3 scripts/explain.py crossings --seq mot17-09 --frames 81 236 \\
        --out images/mot17-09-crossings.jpg
    # MOT17: people in a zone, true against the app, frame by frame
    python3 scripts/explain.py timeline --seq mot17-04 --out images/mot17-04-zone.png
    # Step 7: the slowest stream's speed against how many run at once
    python3 scripts/explain.py streams --out images/streams.png

Every box, ID, foot point and count comes from replaying the board's raw track log
(results/<scene>/tracks.jsonl) through scene.py, the code the board runs; the camera
picture is the source clip (test-data/<scene>/clip.mp4). Everything on the footage is drawn
with the studio brand's fine.Overlay (brand_v4.py, v4): panel 4 is the app's own scene, the
one hud.py draws on the board. The charts are the brand's line chart (brand_v4.chart_lines).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict, deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from replay import load_frames  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402
from shapes import BugShade, bug  # noqa: E402
import brand_v4 as B  # noqa: E402

FONTS = os.path.join(ROOT, "assets", "fonts")
# Brand v4 (brand_v4.py, from the studio's tokens): the surface, and the footage set
BG = B.INK                 # the darkest ground; gaps between tiles
PANEL = B.INK              # plates on footage, panels on a ground
TEXT = B.TEXT
TEXT_2 = B.TEXT_2
ACCENT = B.ACCENT          # copper: the key word or number on a brand surface, never on footage
ACCENT_LINE = B.AZURE      # on footage: a person's trail, a point past the line
WARN = B.WARN

PW, PH = 720, 540          # one panel; the clip is 2x2 = 1440x1080 (4:3)
GAP = 8
FPS = 30


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(os.path.join(FONTS, f"Montserrat-{weight}.ttf"), size)


def bgr(rgb):
    return rgb[2], rgb[1], rgb[0]


def label(img: Image.Image, n: int, text: str) -> None:
    """The panel's number and name, top left, on a dark chip."""
    d = ImageDraw.Draw(img)
    fb, fs = font("Bold", 30), font("SemiBold", 30)
    nw = d.textlength(f"{n}", font=fb)
    tw = d.textlength(text, font=fs)
    d.rectangle([14, 14, 14 + 16 + nw + 12 + tw + 16, 14 + 50], fill=PANEL)
    d.text((30, 22), f"{n}", font=fb, fill=TEXT_2)
    d.text((30 + nw + 12, 22), text, font=fs, fill=TEXT)


def counter_card(img: Image.Image, ins: int, outs: int, note: str, flash: bool) -> None:
    """Panel 4's numbers, large enough to read at GIF size, top right, clear of the
    lines, which run low in the frame."""
    d = ImageDraw.Draw(img)
    cw = 330 if note else 220
    x0, y0 = PW - 14 - cw, 14
    d.rectangle([x0, y0, x0 + cw, y0 + 96], fill=PANEL)
    fl, fn = font("SemiBold", 24), font("ExtraBold", 44)
    d.text((x0 + 24, y0 + 12), "In", font=fl, fill=TEXT_2)
    d.text((x0 + 24, y0 + 38), str(ins), font=fn, fill=WARN if flash else TEXT)
    d.text((x0 + 124, y0 + 12), "Out", font=fl, fill=TEXT_2)
    d.text((x0 + 124, y0 + 38), str(outs), font=fn, fill=WARN if flash else TEXT)
    if note:
        d.text((x0 + 210, y0 + 38), note, font=font("Bold", 24), fill=WARN)


class Crop:
    """A fixed 4:3 window of the 16:9 frame, centerd on the scene's geometry."""

    def __init__(self, w: int, h: int, cx: float):
        self.cw = int(round(h * 4 / 3))
        self.x0 = int(np.clip(cx * w - self.cw / 2, 0, w - self.cw))
        self.h = h
        self.s = PW / self.cw

    def img(self, frame: np.ndarray) -> np.ndarray:
        return cv2.resize(frame[:, self.x0:self.x0 + self.cw], (PW, PH),
                          interpolation=cv2.INTER_AREA)

    def pt(self, x: float, y: float, w: int) -> tuple[int, int]:
        """Normalized frame point -> panel pixel."""
        return int(round((x * w - self.x0) * self.s)), int(round(y * self.h * self.s))


def pipeline(a) -> None:
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{a.scene}.yaml"))
    if not cfg.lines:
        raise SystemExit("the pipeline clip draws a line scene")
    rule = cfg.lines[0]
    cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", a.scene, "clip.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop = Crop(W, H, (rule.a[0] + rule.b[0]) / 2)
    mon = PeopleMonitor(cfg)
    ls = mon.lines[0]
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=int(1.5 * FPS)))

    out = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{2 * PW + GAP}x{2 * PH + GAP}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-threads", "4", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         a.out], stdin=subprocess.PIPE)

    la, lb = crop.pt(*rule.a, W), crop.pt(*rule.b, W)
    shade = BugShade()
    in_sign = ls.line.in_sign
    i = 0
    last_counts, counted_at = (0, 0), -9.0
    for t, fr in load_frames(os.path.join(ROOT, "results", a.scene, "tracks.jsonl")):
        ok, frame = cap.read()
        if not ok:
            break
        mon.update(t, fr)
        people = mon.people
        for b in people:
            tr, foot = trails[b.track_id], (b.x + b.w / 2, b.y + b.h)
            if tr and abs(foot[0] - tr[-1][0]) + abs(foot[1] - tr[-1][1]) > 0.05:
                tr.clear()        # the ID jumped to someone else: start a new trail
            tr.append(foot)
        c = ls.line.counts
        if (c["in"], c["out"]) != last_counts:
            last_counts, counted_at = (c["in"], c["out"]), t
        i += 1
        if t < a.start:
            continue
        if t > a.end:
            break
        base = crop.img(frame)
        geo = (crop.x0 * crop.s, 0, W * crop.s, H * crop.s)     # normalized -> panel px
        S_ = 0.8                                                 # stroke scale on a 720 px panel

        def pbox(b):
            x1, y1 = crop.pt(b.x, b.y, W)
            x2, y2 = crop.pt(b.x + b.w, b.y + b.h, W)
            return (x1, y1, x2 - x1, y2 - y1)

        # 1: the detector's boxes, nothing else (one class: azure)
        o = B.F.Overlay(B.bgr_to_pil(base), S_)
        for b in people:
            o.box(pbox(b))
        p1 = B.pil_to_bgr(o.render())

        # 2: the tracker's IDs, and where each foot point has been for 1.5 s
        o = B.F.Overlay(B.bgr_to_pil(base), S_)
        for b in people:
            pts = [crop.pt(x, y, W) for x, y in trails[b.track_id]]
            if len(pts) > 1:
                o.trail(pts, B.AZURE)
            bb = pbox(b)
            o.box(bb)
            o.chip(bb[0], bb[1], f"#{b.track_id}", box=bb)
        p2 = B.pil_to_bgr(o.render())

        # 3: only the feet against the line, colored by the side the app has them on
        o = B.F.Overlay(B.bgr_to_pil((base * 0.35).astype(np.uint8)), S_)
        o.count_line(la, lb)
        for b in people:
            side = ls.line._side.get(b.track_id)
            fx, fy = crop.pt(b.x + b.w / 2, b.y + b.h, W)
            col = B.AZURE if side == in_sign else B.SEEN if side else B.TEXT_2
            o.dot((fx, fy), col, 9 * 2)
        p3 = B.pil_to_bgr(o.render())

        # 4: the app's own scene (the overlay the board draws), and the count
        p4 = B.pil_to_bgr(B.draw_scene(B.bgr_to_pil(base), mon.scene(), osd=False, s=S_, geo=geo))

        panels = []
        for n, (img, text) in enumerate([(p1, "Find the people"), (p2, "Follow each person"),
                                         (p3, "Feet against the line"), (p4, "Count")], 1):
            im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            label(im, n, text)
            if n == 3:
                d = ImageDraw.Draw(im)
                f = font("SemiBold", 22)
                for k, (txt, col) in enumerate([("behind the line", B.SEEN),
                                                ("past the line", B.AZURE)]):
                    y, x = 18 + k * 32, PW - 14 - 266          # top right
                    d.rectangle([x, y - 4, x + 266, y + 28], fill=PANEL)
                    d.ellipse([x + 12, y + 4, x + 28, y + 20], fill=col)
                    d.text((x + 40, y), txt, font=f, fill=TEXT)
            if n == 4:
                counter_card(im, c["in"], c["out"], "", t - counted_at < 1.0)
            panels.append(np.asarray(im))
        canvas = np.full((2 * PH + GAP, 2 * PW + GAP, 3), BG, np.uint8)
        for k, p in enumerate(panels):
            y, x = (k // 2) * (PH + GAP), (k % 2) * (PW + GAP)
            canvas[y:y + PH, x:x + PW] = p
        out.stdin.write(bug(canvas, "4x3", shade).tobytes())   # the corner mark
    out.stdin.close()
    out.wait()
    print("wrote", a.out)
    if a.gif:
        gif(a.out, a.gif, a.gif_width, a.gif_fps)


# --------------------------------------------------------------------------- MOT17
OK = B.OK
MATCH_FRAMES = 15          # mot_eval.MATCH_S at 30 FPS


def _events(log: str, cfg: SceneConfig):
    """Every frame's boxes by track, and the line crossings as (frame, line, direction,
    track), replaying a log through the scene."""
    mon = PeopleMonitor(cfg)
    boxes, cross = [], []
    for i, (t, fr) in enumerate(load_frames(log)):
        for e in mon.update(t, fr):
            if e["event"] == "line_cross":
                cross.append((i, e["line"], e["direction"], e["track"]))
        boxes.append({b.track_id: b for b in fr.boxes})
    return boxes, cross


def _matched(truth: list, app: list) -> set[int]:
    """Indices of true crossings the app matched (mot_eval's rule: same line and
    direction, within 0.5 s, one to one, closest first)."""
    pairs = sorted((abs(a[0] - g[0]), gi, ai) for gi, g in enumerate(truth)
                   for ai, a in enumerate(app)
                   if g[1:3] == a[1:3] and abs(a[0] - g[0]) <= MATCH_FRAMES)
    used_g, used_a = set(), set()
    for _, gi, ai in pairs:
        if gi not in used_g and ai not in used_a:
            used_g.add(gi)
            used_a.add(ai)
    return used_g


def crossings(a) -> None:
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{a.seq}.yaml"))
    gt_boxes, truth = _events(os.path.join(ROOT, "test-data", a.seq, "gt.jsonl"), cfg)
    _, app = _events(os.path.join(ROOT, "results", a.seq, "tracks.jsonl"), cfg)
    found = _matched(truth, app)
    cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", a.seq, "clip.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    want = sorted(a.frames)
    shots = {}
    mon = PeopleMonitor(cfg)
    for i, (t, fr) in enumerate(load_frames(os.path.join(ROOT, "results", a.seq,
                                                         "tracks.jsonl"))):
        mon.update(t, fr)
        if i in want:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            marks = []                     # the true crossings around this frame, by the person's labeled box
            for gi, (f, _, _, tid) in enumerate(truth):
                if abs(f - i) > 6:
                    continue
                b = gt_boxes[i].get(tid) or gt_boxes[f].get(tid)
                if b is not None:
                    marks.append((b, gi in found))
            n_found = sum(h for _, h in marks)
            n_missed = len(marks) - n_found

            pil = B.bgr_to_pil(img)
            probe = B.F.Overlay(pil)
            heads, x = [], B.F.EDGE * probe.s           # the found and missed figures, bottom left
            for n_, word, col in ((n_found, "found", B.OK), (n_missed, "missed", B.F.PINK)):
                if n_:
                    parts = [(f"{n_}", "Bold", col), (word, "SemiBold", B.TEXT)]   # the figure in its color
                    w, h, *_ = probe._size(B.F.Overlay._parts(parts), round(round(B.F.HEAD * 1.4) * probe.s), None)
                    heads.append((parts, (x, H - B.F.EDGE * probe.s - h, w, h)))
                    x += w + 16 * probe.s
            Wf, Hf = pil.size
            truth_r = [(b.x * Wf - 40, b.y * Hf - 40, b.w * Wf + 80, b.h * Hf + 80) for b, _ in marks]
            im = B.draw_scene(pil, mon.scene(), cfg.camera, hudmod_clock(t), cover=[r for _, r in heads],
                              avoid=truth_r)
            # the true crossings, drawn last over the app's picture so none hides behind its
            # boxes: an outline round the person's labeled box, green when the app found it,
            # pink when it missed it (a second class, not an alert). An outline that would
            # sit on one already drawn moves 14 px further out, so each one shows.
            o = B.F.Overlay(im)
            W_, H_ = im.size
            drawn = []
            for b, hit in sorted(marks, key=lambda m: m[0].w * m[0].h):
                r = (b.x * W_, b.y * H_, b.w * W_, b.h * H_)
                pad = 10 + 14 * sum(1 for q in drawn if B.F._iou(r, q)[1] > 0.3)
                drawn.append(r)
                o.box((r[0] - pad, r[1] - pad, r[2] + 2 * pad, r[3] + 2 * pad), B.OK if hit else B.F.PINK)
            for parts, r in heads:
                o.chip(r[0], r[1], parts, size=round(B.F.HEAD * 1.4), fixed=True, under=True)
            im = o.render()
            shots[i] = (im, n_found, n_missed)
        if i > want[-1]:
            break
    tiles = []
    for i in want:
        im, nf, nm = shots[i]
        print(f"frame {i}: crossings_found={nf} crossings_missed={nm}")
        tiles.append(np.asarray(im.resize((960, 540), Image.LANCZOS)))
    canvas = np.full((540, 960 * len(tiles) + GAP * (len(tiles) - 1), 3), BG, np.uint8)
    for k, tl in enumerate(tiles):
        canvas[:, k * (960 + GAP):k * (960 + GAP) + 960] = tl
    bug(Image.fromarray(canvas), "").save(a.out, quality=88)
    print("wrote", a.out)


def hudmod_clock(t: float) -> str:
    s = int(max(0, t))
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def timeline(a) -> None:
    """True against app zone counts over the clip, frame by frame: the brand's line chart
    (brand_v4.chart_lines, 1600 x 900) with step lines; the app's count is the copper one."""
    import mot_eval
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{a.seq}.yaml"))
    zone = a.zone or cfg.zones[0].name
    gt, _, _ = mot_eval._run(os.path.join(ROOT, "test-data", a.seq, "gt.jsonl"), cfg)
    ap_, _, _ = mot_eval._run(os.path.join(ROOT, "results", a.seq, "tracks.jsonl"), cfg)
    n = min(len(gt), len(ap_))
    tv = [f[zone] for f in gt[:n]]
    av = [f[zone] for f in ap_[:n]]
    within = sum(abs(p - q) <= 1 for p, q in zip(tv, av)) / n
    pts = lambda vals: [(k / FPS, v) for k, v in enumerate(vals)]          # noqa: E731
    im = B.chart_lines(
        [("app", pts(av)), ("true, from MOT17's labels", pts(tv))],
        f"Within 1 person in {within:.0%} of frames",
        f"People in the zone, {cfg.title}, every frame",
        ["MOT17 (motchallenge.net), CC BY-NC-SA 3.0", f"results/{a.seq}/tracks.jsonl"],
        xlabel="seconds", xticks=list(range(0, int(n / FPS) + 1, 5)), step=True, points=False)
    im.save(a.out)
    print("wrote", a.out, f"within 1: {within:.3f}")


def streams(a) -> None:
    """Slowest stream against streams at once, from results/bench_log.csv: the brand's line
    chart (brand_v4.chart_lines, 1600 x 900), both NPU cores in copper."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "bench_log.csv"))))
    # The newest day's runs, which have the FPS while every stream ran (all_at_once.py); where
    # a setting ran twice, the slower run counts.
    newest = max(r["date"] for r in rows)
    worst = {}
    for r in rows:
        if r["date"] == newest and r["all_min_fps"]:
            k = (int(r["streams"]), r["npu_cores"], r["overlay"])
            if k not in worst or float(r["all_min_fps"]) < float(worst[k]["all_min_fps"]):
                worst[k] = r
    rows = [worst[k] for k in sorted(worst)]
    series = {"both NPU cores": [], "1 NPU core": [], "both cores, IMSDK's overlay": []}
    for r in rows:
        n, fps = int(r["streams"]), float(r["all_min_fps"])
        key = ("both cores, IMSDK's overlay" if r["overlay"] == "native"
               else "both NPU cores" if r["npu_cores"] == "2" else "1 NPU core")
        series[key].append((n, fps))
    held = max(n for n, v in series["both NPU cores"] if v >= 30)
    im = B.chart_lines(
        list(series.items()), f"{held} streams at 30 FPS or more",
        "The slowest stream's FPS while all of them run, 1080p files, rules and overlay on",
        "results/bench_log.csv", xlabel="streams at once", xticks=list(range(6, 13)),
        ref=(30, "30 FPS, a live camera"), values=True, ymin=20)
    im.save(a.out)
    print("wrote", a.out)


def gif(src: str, dst: str, width: int, fps: int, seconds: float | None = None, colors: int = 128,
        start: float = 0.0) -> None:
    """A README GIF from an MP4, `seconds` from `start`: its own palette, no dithering, and a light
    denoise over time, so still parts of the picture stay still and cost nothing."""
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,hqdn3d=0.8:0.8:5:5"
    cut = ["-ss", str(start)] + (["-t", str(seconds)] if seconds else [])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", os.environ.get("X264_THREADS", "4"), *cut, "-i", src, "-lavfi",
                    vf + f",split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle", dst], check=True)
    print("wrote", dst, f"{os.path.getsize(dst) / 1e6:.1f} MB")


def clips(dst: str) -> None:
    """A clean frame of six stock clips with their scene names (README, Step 2)."""
    w, h = 426, 240
    im = Image.new("RGB", (3 * w + 2, 2 * h + 1), B.INK)
    d, f = ImageDraw.Draw(im), font("Bold", 18)
    for i, (name, t) in enumerate([("queue", 5), ("waiting-room", 16), ("store-door", 12),
                                   ("terminal", 8), ("concourse", 15), ("gate", 8)]):
        cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", name, "clip.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        fr = cv2.resize(cap.read()[1], (w, h), interpolation=cv2.INTER_AREA)
        cap.release()
        x, y = (i % 3) * (w + 1), (i // 3) * (h + 1)
        im.paste(Image.fromarray(fr[:, :, ::-1]), (x, y))
        d.rectangle([x, y, x + d.textlength(name, font=f) + 20, y + 30], fill=B.INK)
        d.text((x + 10, y + 5), name, font=f, fill=TEXT)
    (B.L.T.paste_bug(im) or im).save(dst, quality=90)
    print("wrote", dst)


def reset(dst: str, times=(30.5, 30.9)) -> None:
    """The waiting area just before and just after a seated person gets a new track ID: the
    timer starts again (README, limits)."""
    name = "waiting-room"
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{name}.yaml"))
    mon = PeopleMonitor(cfg)
    cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", name, "clip.mp4"))
    w, h = 636, 480
    im = Image.new("RGB", (2 * w + 8, h), B.INK)
    want = list(times)
    for t, fr in load_frames(os.path.join(ROOT, "results", name, "tracks.jsonl")):
        ok, f = cap.read()
        mon.update(t, fr)
        if not ok or not want:
            break
        if t < want[0]:
            continue
        i = len(times) - len(want)
        pic = B.draw_scene(B.bgr_to_pil(f), mon.scene(), cfg.camera, hudmod_clock(t), osd=False, tags=False)
        W, H = pic.size
        ch = int(0.42 * H)
        cw = ch * w // h
        x0 = int(0.89 * W) - cw
        tile = pic.crop((x0, int(0.29 * H), x0 + cw, int(0.29 * H) + ch)).resize((w, h), Image.LANCZOS)
        d, f = ImageDraw.Draw(tile), font("Bold", 26)
        text = f"At {want.pop(0):.1f} s"
        d.rectangle([14, h - 58, 14 + 28 + d.textlength(text, font=f), h - 14], fill=PANEL)
        d.text((28, h - 52), text, font=f, fill=TEXT)
        im.paste(tile, (i * (w + 8), 0))
    (B.L.T.paste_bug(im) or im).save(dst, quality=90)
    print("wrote", dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("--scene", default="gate")
    p.add_argument("--start", type=float, default=7.0)
    p.add_argument("--end", type=float, default=15.8)
    p.add_argument("--out", required=True)
    p.add_argument("--gif")
    p.add_argument("--gif-width", type=int, default=800)
    p.add_argument("--gif-fps", type=int, default=10)
    p = sub.add_parser("gif", help="a README GIF from any MP4 (the walls: 8 s from the start)")
    p.add_argument("src")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--seconds", type=float)
    p.add_argument("--colors", type=int, default=128)
    p.add_argument("--start", type=float, default=0.0)
    p = sub.add_parser("reset")
    p.add_argument("--out", required=True)
    p = sub.add_parser("clips")
    p.add_argument("--out", required=True)
    p = sub.add_parser("crossings")
    p.add_argument("--seq", default="mot17-09")
    p.add_argument("--frames", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("timeline")
    p.add_argument("--seq", default="mot17-04")
    p.add_argument("--zone")
    p.add_argument("--out", required=True)
    p = sub.add_parser("streams")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "reset":
        return reset(a.out)
    if a.cmd == "clips":
        return clips(a.out)
    if a.cmd == "gif":
        return gif(a.src, a.out, a.width, a.fps, a.seconds, a.colors, a.start)
    {"pipeline": pipeline, "crossings": crossings, "timeline": timeline,
     "streams": streams}[a.cmd](a)


if __name__ == "__main__":
    main()
