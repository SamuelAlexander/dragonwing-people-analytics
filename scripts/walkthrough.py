#!/usr/bin/env python3
"""How one camera becomes a count, one step at a time: a video for the guide's edit.

    # media/walkthrough_16x9.mp4, _4x3, _4x5 and _9x16 (scripts/shapes.py)
    python3 scripts/walkthrough.py --out media/walkthrough

Six steps, each over the same few seconds of a scene, adding one layer at a time:
find the people, follow each one, keep one point per person, check it against the
line, send the event, and the same points against a zone with a timer. The 16:9 cut
puts the step card on the picture; the other shapes give it a band above a picture
cropped round the scene, with the count or the JSON on it or below it.

Every box, ID, point, count and event comes from replaying the board's track log
(results/<scene>/tracks.jsonl) through scene.py, the code the board runs. The picture
is the source clip (test-data/<scene>/clip.mp4); everything on it is drawn with the studio
brand's fine.Overlay (brand_v4.py, v4), and steps 5 and 6 draw the app's own scene (what
hud.py draws on the board). Stock clips only (Pexels).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict, deque

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hud as hudmod  # noqa: E402
import brand_v4 as B  # noqa: E402
from shapes import (SAFE, SIZES, BugShade, Encoder, bg_canvas, bug, out_path, paste_bgr, picture,  # noqa: E402
                    show_safe, wrap)
from explain import (ACCENT, ACCENT_LINE, BG, PANEL, TEXT, TEXT_2, WARN,  # noqa: E402
                     bgr, font)
from replay import load_frames  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402

FPS = 30
W, H = 1920, 1080                 # the clips and the 16:9 cut
CARD = B.INK              # step cards are ink plates (on footage and on the ground alike)
CHIP = B.LINE             # where a step runs: NPU, CPU, MQTT
CARD_OURS = B.INK
OURS_LINE = B.TEXT_2      # "YOUR CODE": an outlined tag

# step, title, what it does, where it runs, scene, start s, end s
STEPS = [
    (1, "Find the people", "YOLOX draws a box around every person\nin every frame.",
     "NPU", "store-door", 11.0, 15.5),
    (2, "Follow each person", "The tracker gives each person an ID and keeps it\nfrom frame to frame.",
     "CPU", "store-door", 11.0, 15.5),
    (3, "Keep the foot point", "Each person becomes the bottom center\nof their box: where they stand.",
     "OURS", "store-door", 11.0, 15.5),
    (4, "Check the line", "A person counts once their point crosses the line\nand stays on the other side.",
     "OURS", "store-door", 11.0, 15.5),
    (5, "Send the event", "Each crossing goes out as JSON over MQTT,\nfor a dashboard or anything else to use.",
     "CPU", "store-door", 11.0, 15.5),
    (6, "Or a zone and a timer", "The same points against a zone: who is in the seats,\nand for how long.",
     "OURS", "waiting-room", 17.5, 22.5),
]
# 16:9 and 4:3: which side the step card and the JSON card go, clear of the people and
# the geometry. Other shapes crop round the geometry's middle, or round FOCUS (normalized
# x): the store door's people come in from the left edge.
CARD_AT = {"store-door": ("right", "right"), "waiting-room": ("right", "left")}
FOCUS = {"store-door": 0.27}


# ---------------------------------------------------------------- frame-space layers
def foot(b) -> tuple[float, float]:
    return b.x + b.w / 2, b.y + b.h


def px(p) -> tuple[int, int]:
    return int(round(p[0] * W)), int(round(p[1] * H))


def fpx(p) -> tuple[float, float]:
    return p[0] * W, p[1] * H


def fbox(b) -> tuple[float, float, float, float]:
    return b.x * W, b.y * H, b.w * W, b.h * H


def ring(o, p, r, col) -> None:
    """A thin ring round a point (a crossing's pulse)."""
    pts = [(p[0] + r * np.cos(a), p[1] + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 41)]
    o.path(pts, col, 4.0)


# ---------------------------------------------------------------- cards (Pillow)
def chip(d: ImageDraw.ImageDraw, x, y, where: str, size=22) -> None:
    f = font("Bold", size)
    text = "YOUR CODE" if where == "OURS" else where
    tw = d.textlength(text, font=f)
    if where == "OURS":
        d.rectangle([x, y, x + tw + 24, y + size + 16], outline=TEXT, width=2)
        d.text((x + 12, y + 7), text, font=f, fill=TEXT)
    else:
        d.rectangle([x, y, x + tw + 24, y + size + 16], fill=CHIP)
        d.text((x + 12, y + 7), text, font=f, fill=TEXT)


def step_card(d, x, y, w, step, scale=1.0) -> int:
    """The step's number and name, what it does, and where it runs; returns its height."""
    n, title, what, where = step[:4]
    ours = where == "OURS"
    ft, fw = font("ExtraBold", int(44 * scale)), font("SemiBold", int(28 * scale))
    lines = what.split("\n")
    h = int((32 + 54 + 14 + len(lines) * 38 + 18 + 40 + 28) * scale)
    d.rectangle([x, y, x + w, y + h], fill=CARD_OURS if ours else CARD)
    cx, cy = x + int(32 * scale), y + int(28 * scale)
    nw = d.textlength(f"{n}", font=ft)
    d.text((cx, cy), f"{n}", font=ft, fill=TEXT_2)
    d.text((cx + nw + 20 * scale, cy), title, font=ft, fill=TEXT)
    cy += int(68 * scale)
    for ln in lines:
        d.text((cx, cy), ln, font=fw, fill=TEXT_2)
        cy += int(38 * scale)
    chip(d, cx, cy + int(16 * scale), where, int(22 * scale))
    return h


def count_card(d, x, y, ins, outs, flash, scale=1.0) -> None:
    w, h = int(330 * scale), int(130 * scale)
    d.rectangle([x, y, x + w, y + h], fill=PANEL)
    fl, fn = font("SemiBold", int(28 * scale)), font("ExtraBold", int(60 * scale))
    for k, (lab, v) in enumerate([("In", ins), ("Out", outs)]):
        xx = x + int((32 + k * 150) * scale)
        d.text((xx, y + int(14 * scale)), lab, font=fl, fill=TEXT_2)
        d.text((xx, y + int(46 * scale)), str(v), font=fn, fill=TEXT)


def side_legend(d, x, y, scale=1.0) -> None:
    f = font("SemiBold", int(26 * scale))
    for k, (txt, col) in enumerate([("not over the line", B.SEEN),
                                    ("over the line, inside", B.AZURE)]):
        yy = y + int(k * 44 * scale)
        d.rectangle([x, yy, x + int(360 * scale), yy + int(40 * scale)], fill=PANEL)
        r = int(10 * scale)
        cx, cy = x + int(26 * scale), yy + int(20 * scale)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        d.text((x + int(48 * scale), yy + int(5 * scale)), txt, font=f, fill=TEXT)


def json_card(d, x, y, topic, event, scale=1.0) -> int:
    keys = [k for k in event if k != "frame"]
    fh, fk = font("Bold", int(22 * scale)), font("SemiBold", int(25 * scale))
    lh = int(34 * scale)
    h = int(66 * scale) + lh * (len(keys) + 2)
    w = int(640 * scale)
    d.rectangle([x, y, x + w, y + h], fill=PANEL)
    chip(d, x + int(28 * scale), y + int(16 * scale), "MQTT", int(18 * scale))
    d.text((x + int(130 * scale), y + int(20 * scale)), topic, font=fh, fill=TEXT_2)
    yy = y + int(66 * scale)
    d.text((x + int(28 * scale), yy), "{", font=fk, fill=TEXT)
    for i, k in enumerate(keys):
        yy += lh
        v = json.dumps(event[k]) + ("," if i < len(keys) - 1 else "")
        kx = x + int(52 * scale)
        d.text((kx, yy), f'"{k}": ', font=fk, fill=TEXT_2)
        d.text((kx + d.textlength(f'"{k}": ', font=fk), yy), v, font=fk, fill=TEXT)
    d.text((x + int(28 * scale), yy + lh), "}", font=fk, fill=TEXT)
    return h


# ---------------------------------------------------------------- one step
def run_step(step, emit) -> None:
    n, _, _, _, scene, start, end = step
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{scene}.yaml"))
    cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", scene, "clip.mp4"))
    mon = PeopleMonitor(cfg)
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=int(1.5 * FPS)))
    pulses: list[tuple[float, tuple[int, int]]] = []
    last_event, ev_at = None, -9.0
    counted_at = -9.0
    geo = [p for z in cfg.zones for p in z.polygon] + [p for ln in cfg.lines for p in (ln.a, ln.b)]
    cx = (min(p[0] for p in geo) + max(p[0] for p in geo)) / 2
    focus = FOCUS.get(scene, cx)
    for t, fr in load_frames(os.path.join(ROOT, "results", scene, "tracks.jsonl")):
        ok, frame = cap.read()
        if not ok:
            break
        evs = mon.update(t, fr)
        people = mon.people
        for b in people:
            tr, f = trails[b.track_id], foot(b)
            if tr and abs(f[0] - tr[-1][0]) + abs(f[1] - tr[-1][1]) > 0.05:
                tr.clear()        # the ID jumped to someone else: start a new trail
            tr.append(f)
        for e in evs:
            if e["event"] in ("line_cross", "dwell_over"):
                last_event, ev_at = e, t
            if e["event"] == "line_cross":
                counted_at = t
                b = next((b for b in people if b.track_id == e["track"]), None)
                if b is not None:
                    pulses.append((t, fpx(foot(b))))
        if t < start:
            continue
        if t > end:
            break

        pil = B.bgr_to_pil(frame if n not in (3, 4) else (frame * 0.4).astype(np.uint8))
        if n in (1, 2):
            o = B.F.Overlay(pil)
            for b in people:                              # 1: the detector's boxes (one class: azure)
                if n == 2 and len(trails[b.track_id]) > 1:
                    o.trail([fpx(p) for p in trails[b.track_id]], B.AZURE)
                o.box(fbox(b))
                if n == 2:                                # 2: the tracker's IDs
                    o.chip(b.x * W, b.y * H, f"#{b.track_id}", box=fbox(b))
            img = B.pil_to_bgr(o.render())
        elif n in (3, 4):
            o = B.F.Overlay(pil)
            if n == 4:
                rule = cfg.lines[0]
                a_, b_ = fpx(rule.a), fpx(rule.b)
                o.count_line(a_, b_)
                B._arrow(o, a_, b_, {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}[rule.in_dir],
                         B.AQUA, o.s)
            ls = mon.lines[0] if mon.lines else None
            for b in people:
                o.ticks(fbox(b))                          # seen: the people stay in view, quietly
                tail = list(trails[b.track_id])[-int(0.7 * FPS):]
                if len(tail) > 1:
                    o.path([fpx(p) for p in tail], B.SEEN, 3.0)
                col = B.SEEN
                if n == 4 and ls is not None and ls.line._side.get(b.track_id) == ls.line.in_sign:
                    col = B.AZURE
                o.dot(fpx(foot(b)), col, 12 * 2)
            if n == 4:
                for pt0, p in pulses:
                    age = t - pt0
                    if 0 <= age < 0.7:
                        ring(o, p, 16 + age * 110, B.AZURE)
            img = B.pil_to_bgr(o.render())
        topic = f"people/{scene}/events"
        show_json = n >= 5 and last_event is not None and ev_at >= start
        if n >= 5:    # the app's own picture; the cropped shapes leave out the corner plates, which a crop would cut
            sc, clock = mon.scene(), hudmod.clock_text(t)
            cover = cards_16x9(n, CARD_AT[scene], last_event if show_json else None)
            img = (B.pil_to_bgr(B.draw_scene(pil, sc, cfg.camera, clock, cover=cover)),
                   B.pil_to_bgr(B.draw_scene(pil, sc, cfg.camera, clock, osd=False)))

        c = mon.lines[0].line.counts if mon.lines else None
        flash = t - counted_at < 1.0
        emit(t, n, img, focus, CARD_AT[scene], c, flash, last_event if show_json else None, topic)
    cap.release()


# ---------------------------------------------------------------- the layouts
def cards_16x9(n, sides, event) -> list:
    """The rects (x, y, w, h) wide() covers with the step card and the JSON card, so the
    app's picture under them keeps its labels clear (brand_v4.draw_scene's cover)."""
    side, jside = sides
    cw = 800 if n < 5 else 720
    scale = 1.0 if n < 5 else 0.9
    lines = STEPS[n - 1][2].split("\n")
    out = [(W - 48 - cw if side == "right" else 48, 96 if n >= 5 else 48, cw,
            int((32 + 54 + 14 + len(lines) * 38 + 18 + 40 + 28) * scale))]
    if event is not None:
        jh = 66 + 34 * (len([k for k in event if k != "frame"]) + 2)
        out.append((W - 48 - 640 if jside == "right" else 48, H - 90 - jh, 640, jh))
    return out


def wide(img, n, sides, counts, flash, event, topic) -> np.ndarray:
    """16:9: the step card and the numbers on the picture, clear of the people."""
    side, jside = sides
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    cw = 800 if n < 5 else 720
    x = W - 48 - cw if side == "right" else 48
    y = 96 if n >= 5 else 48                      # under the HUD's camera tag
    step_card(d, x, y, cw, STEPS[n - 1], scale=1.0 if n < 5 else 0.9)
    bx = W - 48 - 640 if jside == "right" else 48
    if n == 4:
        side_legend(d, W - 48 - 360, 360)
        count_card(d, W - 48 - 330, H - 90 - 130, counts["in"], counts["out"], flash)
    if event is not None:
        keys = len([k for k in event if k != "frame"])
        jh = 66 + 34 * (keys + 2)
        json_card(d, bx, H - 90 - jh, topic, event)     # clear of the corner mark
    return np.asarray(im)


def json_compact(d, x, y, w, topic, event, scale=1.0) -> int:
    """The event as the broker carries it, one compact JSON object wrapped to width."""
    body = json.dumps({k: v for k, v in event.items() if k != "frame"})
    fh, fk = font("Bold", int(22 * scale)), font("SemiBold", int(26 * scale))
    lines = wrap(d, body, fk, w - 56 * scale, sep=", ")
    lh = int(36 * scale)
    h = int(70 * scale) + lh * len(lines)
    d.rectangle([x, y, x + w, y + h], fill=PANEL)
    cw = chip_w(d, "MQTT", int(18 * scale))
    chip(d, x + int(28 * scale), y + int(16 * scale), "MQTT", int(18 * scale))
    d.text((x + int(28 * scale) + cw + 14, y + int(20 * scale)), topic, font=fh, fill=TEXT_2)
    for k, ln in enumerate(lines):
        d.text((x + int(28 * scale), y + int(64 * scale) + k * lh), ln, font=fk, fill=TEXT)
    return h


def chip_w(d, text, size) -> float:
    return d.textlength(text, font=font("Bold", size)) + 24


def info(d, x, y, w, n, counts, flash, event, topic, scale=1.0) -> None:
    """The numbers under the picture: the count (step 4), the event (5, 6), or which step."""
    if n == 4:
        count_card(d, x, y, counts["in"], counts["out"], flash, scale)
        side_legend(d, x + int(370 * scale), y + int(18 * scale), scale)
    elif event is not None:
        json_compact(d, x, y, w, topic, event, scale)
    elif n < 4:
        f = font("SemiBold", int(34 * scale))
        txt = f"Step {n} of {len(STEPS)}"
        d.text((x, y + int(20 * scale)), txt, font=f, fill=TEXT_2)


def card_h(n, scale) -> int:
    lines = STEPS[n - 1][2].count("\n") + 1
    return int((32 + 54 + 14 + lines * 38 + 18 + 40 + 28) * scale)


def shaped(shape, img, n, focus, sides, counts, flash, event, topic) -> np.ndarray:
    """4:3, 4:5 and 9:16: a band for the step card above the picture, the numbers on
    the picture (4:3) or in a band below it (4:5, 9:16)."""
    SW, SH = SIZES[shape]
    im = bg_canvas((SW, SH))
    d = ImageDraw.Draw(im)
    if shape == "4x3":
        band, ph = 250, 830
        paste_bgr(im, picture(img, SW, ph, focus), 0, band)
        step_card(d, 40, (band - card_h(n, 0.85)) // 2, SW - 80, STEPS[n - 1], 0.85)
        # numbers on the picture, on the same side as on 16:9
        jside = sides[1]
        if n == 4:
            count_card(d, SW - 40 - 330, SH - 90 - 130, counts["in"], counts["out"], flash)
            side_legend(d, SW - 40 - 360, band + 30)
        elif event is not None:
            probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
            jh = json_compact(probe, 0, 0, 620, topic, event)
            json_compact(d, SW - 40 - 620 if jside == "right" else 40, SH - 90 - jh, 620,
                         topic, event)
        return np.asarray(im)
    if shape == "4x5":
        band, ph = 300, 790
        paste_bgr(im, picture(img, SW, ph, focus), 0, band)
        step_card(d, 40, (band - card_h(n, 0.9)) // 2, SW - 80, STEPS[n - 1], 0.9)
        info(d, 40, band + ph + 24, SW - 80, n, counts, flash, event, topic, 0.95)
        return np.asarray(im)
    # 9:16, everything that carries information inside the safe zone
    x1, y1, x2, y2 = SAFE
    cy = y1 + 10
    step_card(d, x1, cy, x2 - x1, STEPS[n - 1], 1.05)
    py, ph = cy + card_h(n, 1.05) + 24, 640
    paste_bgr(im, picture(img, SW, ph, focus, cols=(x1, x2)), 0, py)
    info(d, x1, py + ph + 24, x2 - x1, n, counts, flash, event, topic, 1.05)
    return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="path prefix: <out>_<shape>.mp4")
    ap.add_argument("--shapes", default="16x9,4x3,4x5,9x16")
    ap.add_argument("--stills", help="folder for one PNG per step and shape (9:16 with the "
                                     "safe zone drawn), to check the look")
    a = ap.parse_args()
    shapes = a.shapes.split(",")
    enc = {s: Encoder(out_path(a.out, s), SIZES[s]) for s in shapes}
    saved = set()
    shades = {s: BugShade() for s in shapes}
    last_n = [0]

    def emit(t, n, img, focus, sides, counts, flash, event, topic):
        mid = (STEPS[n - 1][5] + STEPS[n - 1][6]) / 2 + (1.2 if n >= 5 else 0)
        keep = a.stills and n not in saved and t >= mid
        if n != last_n[0]:                 # a cut: choose the mark's shade afresh
            last_n[0] = n
            for sh in shades.values():
                sh.reset()
        full, bare = img if isinstance(img, tuple) else (img, img)
        for s in shapes:
            fr = (wide(full, n, sides, counts, flash, event, topic) if s == "16x9" else
                  shaped(s, bare, n, focus, sides, counts, flash, event, topic))
            fr = bug(fr, s, shades[s], ground=s in ("4x5", "9x16"))   # those end on a band of ground
            enc[s].write(fr)
            if keep:
                os.makedirs(a.stills, exist_ok=True)
                pic = show_safe(fr) if s == "9x16" else Image.fromarray(fr)
                pic.save(os.path.join(a.stills, f"step{n}_{s}.png"))
        if keep:
            saved.add(n)

    for step in STEPS:
        run_step(step, emit)
    for e in enc.values():
        e.close()
    print("wrote", ", ".join(out_path(a.out, s) for s in shapes))


if __name__ == "__main__":
    main()
