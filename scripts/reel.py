#!/usr/bin/env python3
"""The scenes film, the clips behind the README's scene GIFs, and the MOT17 clip.

    # the film: the store's doors, the AI-generated doorway and the departures hall, under 20 s:
    # media/scenes_16x9.mp4, _4x3, _4x5, _9x16 (shapes.py)
    python3 scripts/reel.py film --out media/scenes
    # every scene shown in the README, each with its YAML file's name (scripts/render_media.sh cuts the GIFs)
    python3 scripts/reel.py stock --out media/readme_scenes --shapes 4x3
    # MOT17-04 with the true zone count beside the app's, live (CC BY-NC-SA 3.0, so this clip is
    # CC BY-NC-SA 3.0 too: keep it apart from the film, and credit MOT17 wherever it is posted)
    python3 scripts/reel.py mot17-film --out media/mot17
    # the same with the line crossings too, for the README's GIF
    python3 scripts/reel.py mot17 --out media/readme_mot17 --shapes 4x3

The picture is each scene's source clip (test-data/<scene>/clip.mp4) with the app's scene
drawn on it: the board's track log (results/<scene>/tracks.jsonl) replayed through scene.py
and drawn with the studio brand's fine.Overlay (brand_v4.py, v4), frame by frame at the
clip's own rate; the numbers in the other shapes' bands and the MOT17 true/app card come
from replaying the board's track log (results/<scene>/tracks.jsonl) through scene.py, and
the truth from MOT17's labels (test-data/<seq>/gt.jsonl) through the same code
(mot_eval.py). The gate and MOT17-02 are left out: the gate is the guide's failure case,
and MOT17-02's footage may not be shown.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from explain import ACCENT, BG, PANEL, TEXT, TEXT_2, font  # noqa: E402
import brand_v4 as B  # noqa: E402
from hud import clock_text  # noqa: E402
from render_hero import streams_held  # noqa: E402
from replay import load_frames  # noqa: E402
from shapes import (SAFE, SIZES, BugShade, Encoder, bg_canvas, bug, out_path, paste_bgr, picture,  # noqa: E402
                    show_safe, wrap)
from scene import PeopleMonitor, SceneConfig  # noqa: E402

FPS = 30
W, H = 1920, 1080
CARD, CHIP = B.INK, B.LINE       # a caption card on footage is an ink plate; a file chip a hairline-colored tag
APP_ON_FOOTAGE = B.AZURE         # the app's numbers: azure over footage (the app's color there), copper on a ground

# scene, start s, seconds, what the rule does (one or two lines), caption corner (16:9)
STOCK = [
    ("queue", 5.0, 6.0, "Counts who is in the front lanes,\nand for how long.", "br"),
    ("waiting-room", 16.0, 6.0, "Amber while the 20 s timer runs,\nred once a stay passes it.", "bl"),
    ("store-door", 10.5, 6.0, "A line on the pavement counts\nshoppers in and out.", "tr2"),
    ("door", 30.0, 6.5, "The same line rule,\nfrom a different YAML file.", "tr2"),
    ("doorway", 0.4, 4.6, "Two people in within 1.5 s: an alert.\nAn AI-generated clip: it shows\nthe rule, not its accuracy.", "tr2"),
    ("terminal", 4.0, 6.0, "A line across the hall counts\npassengers through to departures.", "tr2"),
    ("concourse", 10.0, 6.0, "The hardest scene: far and\nhalf-hidden people are missed.", "tr2"),
]
# written in the picture for the scene's whole length: this footage is not real
TAGS = {"doorway": "AI-generated"}
MOT17 = [
    ("mot17-04", 10.0, 10.0, "The app's count against\nMOT17's labels.", "tr2"),
]
# The film: only the scenes whose counts hold, no cards between them, and no file names.
FILM = [
    ("store-door", 12.4, 7.0, "A line on the pavement counts\nshoppers in and out.", "tr2"),
    ("doorway", 0.4, 4.4, "Two people in within 1.5 s:\nan alert.", "tr2"),
    ("terminal", 4.0, 6.9, "A line across the hall counts\npassengers through to departures.", "tr2"),
]
TITLE, TITLE_S = ("Count people", "in and out"), 2.0      # over the first scene as it runs; second line in copper
CLOSE = ("1080p streams at once,", "each at 30 FPS or more")    # after the number, over the last scene
CLOSE_S = 3.2
streams_held = functools.lru_cache(streams_held)
# where the picture is cropped round (normalized x) for the narrower shapes; default the
# middle of the scene's geometry
FOCUS = {"queue": 0.33, "waiting-room": 0.72, "store-door": 0.27, "door": 0.45,
         "doorway": 0.52, "terminal": 0.55, "concourse": 0.52, "mot17-04": 0.45, "mot17-09": 0.45}


# ---------------------------------------------------------------- one scene's data
class Scene:
    def __init__(self, name: str, truth: bool, zones_only: bool = False):
        self.name = name
        self.cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{name}.yaml"))
        self.cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", name, "clip.mp4"))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or FPS
        mon = PeopleMonitor(self.cfg)
        self.times, self.metrics, self.scenes = [], [], []
        self.drawn_at, self.drawn = None, None
        t0 = None                              # IMSDK's first timestamp is 2 or 3 frames, not 0
        for t, fr in load_frames(os.path.join(ROOT, "results", name, "tracks.jsonl")):
            mon.update(t, fr)
            t0 = t if t0 is None else t0
            self.times.append(t - t0)
            sc = mon.scene()
            if zones_only:
                sc["lines"] = []
            self.scenes.append(sc)
            self.metrics.append([m for z in sc["zones"] for m in z["metrics"]
                                 if m[0] not in ("Capacity",)] +
                                [m for ln in sc["lines"] for m in ln["metrics"]])
        self.zones_only = zones_only
        self.truth = None
        if truth:
            import mot_eval
            gt, _, gx = mot_eval._run(os.path.join(ROOT, "test-data", name, "gt.jsonl"), self.cfg)
            ap, _, ax = mot_eval._run(os.path.join(ROOT, "results", name, "tracks.jsonl"), self.cfg)
            self.truth = (gt, ap, gx, ax, self.cfg.zones[0].name)

    def card_spot(self, start: float, secs: float, w: int, h: int, pos: str):
        """Where a card w x h goes on the 16:9 picture for this section: the spot that
        covers the fewest people (and their labels) over the section's frames, clear of the
        corner plates, the line and the credit, and off the zones where it can; the scene's
        usual corner wins a tie."""
        i0 = int(np.searchsorted(self.times, start))
        i1 = int(np.searchsorted(self.times, start + secs))
        occ = np.zeros((H // 8, W // 8), np.float32)              # people-seconds per 8 px cell
        for sc in self.scenes[i0:i1]:
            for p in sc["people"]:
                b = p["box"]
                x0, y0 = int(b.x * W / 8), int((b.y * H - 50) / 8)  # the label above the box too
                x1, y1 = int((b.x + b.w) * W / 8) + 1, int((b.y + b.h) * H / 8) + 1
                occ[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] += 1
        zm = Image.new("L", (W // 8, H // 8), 0)                     # the zones: what the count is about
        for z in self.cfg.zones:
            ImageDraw.Draw(zm).polygon([(x * W / 8, y * H / 8) for x, y in z.polygon], fill=1)
        occ += np.asarray(zm, np.float32) * 0.15 * max(1, i1 - i0)
        for ln in self.cfg.lines:                                    # the line and its tag
            for q in np.linspace(0, 1, 40):
                x, y = ln.a[0] + (ln.b[0] - ln.a[0]) * q, ln.a[1] + (ln.b[1] - ln.a[1]) * q
                occ[max(0, int(y * H / 8) - 3):int(y * H / 8) + 3, max(0, int(x * W / 8) - 3):int(x * W / 8) + 3] += 5
        ii = np.pad(occ.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        home = corner(pos, w, h)
        best = None
        for y in range(120, H - 90 - h + 1, 16):                     # under the corner plates, above the credit
            for x in range(48, W - 48 - w + 1, 16):
                if x < 700 and y < 200:
                    continue                                         # the title and numbers plates, top left
                cx0, cy0, cx1, cy1 = x // 8, y // 8, (x + w) // 8, (y + h) // 8
                cost = ii[cy1, cx1] - ii[cy0, cx1] - ii[cy1, cx0] + ii[cy0, cx0]
                key = (round(float(cost), 1), abs(x - home[0]) + abs(y - home[1]))
                if best is None or key < best[0]:
                    best = (key, (x, y))
        return best[1]

    def frame(self, vt: float, osd: bool = True, cover=()):
        """The clip's frame at video time vt with the app's scene for it drawn on (BGR,
        full size), and the scene's index. Read at the clip's own rate, in step with the
        track log's times. osd=False leaves out the corner plates (title, metrics, clock),
        for the shapes that crop the picture and carry the numbers in a band instead."""
        want = int(vt * self.fps)
        k = min(want, len(self.times) - 1)                # the log has a line for every frame
        if (want, k, osd, tuple(cover)) == self.drawn_at:
            return self.drawn, k
        at = getattr(self, "_at", -9)
        if want != at:
            if want != at + 1:                            # seek only when not reading on
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            ok, f = self.cap.read()
            if ok and f.shape[1] != W:                    # the doorway clip is 720p
                f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)
            self._at, self._f = want, (f if ok else None)
        f = self._f
        if f is None:
            return None, k
        pic = B.draw_scene(B.bgr_to_pil(f), self.scenes[k], self.cfg.camera, clock_text(vt), osd=osd,
                           cover=cover)
        self.drawn_at, self.drawn = (want, k, osd, tuple(cover)), B.pil_to_bgr(pic)
        return self.drawn, k


# ---------------------------------------------------------------- drawing
def chip(d, x, y, text, size=22, dark=False):
    f = font("Bold", size)
    tw = d.textlength(text, font=f)
    d.rectangle([x, y, x + tw + 24, y + size + 16], fill=CHIP if not dark else PANEL)
    d.text((x + 12, y + 7), text, font=f, fill=TEXT)
    return tw + 24


def ai_tag(im, x, y_bottom, name):
    """TAGS on the picture itself for the scene's whole length, its bottom-left corner at
    (x, y_bottom): 1.5 % of the short side, white at 60 % over a soft shadow, no box."""
    if name not in TAGS:
        return
    f = font("SemiBold", round(0.015 * min(im.size)))
    w, h = int(f.getlength(TAGS[name])) + 24, f.size + 24
    box = (int(x) - 12, int(y_bottom) - h + 12)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((12, h - 14), TAGS[name], font=f, fill=255, anchor="ls")
    im.paste((0, 0, 0), box, mask.filter(ImageFilter.GaussianBlur(3)).point(lambda v: min(255, int(v * 1.2))))
    im.paste((255, 255, 255), box, mask.point(lambda v: int(v * 0.6)))


def caption_card(d, x, y, what, yaml, scale=1.0, w=None):
    lines = what.split("\n")
    f = font("SemiBold", int(30 * scale))
    w = w or int(max(d.textlength(ln, font=f) for ln in lines) + 64 * scale)
    h = int((24 + len(lines) * 40 + 14 + 38 + 24) * scale)
    if not yaml:
        h -= int(52 * scale)
    d.rectangle([x, y, x + w, y + h], fill=CARD)
    yy = y + int(22 * scale)
    for ln in lines:
        d.text((x + int(32 * scale), yy), ln, font=f, fill=TEXT)
        yy += int(40 * scale)
    if yaml:
        chip(d, x + int(32 * scale), yy + int(12 * scale), yaml, int(20 * scale))
    return w, h


def truth_rows(sc: Scene, k: int, vt: float):
    """[(label, true, app)] for the zone now and the crossings so far."""
    gt, ap, gx, ax, zone = sc.truth
    k = min(k, len(gt) - 1, len(ap) - 1)
    rows = [("In the zone now", gt[k][zone], ap[k][zone])]
    if sc.cfg.lines and not sc.zones_only:
        rows.append(("Line crossings so far", sum(1 for c in gx if c[0] <= k),
                     sum(1 for c in ax if c[0] <= k)))
    return rows


def truth_card(d, x, y, rows, scale=1.0, app=APP_ON_FOOTAGE):
    fl, fh, fn = (font("SemiBold", int(26 * scale)), font("Bold", int(22 * scale)),
                  font("ExtraBold", int(52 * scale)))
    w, rh = int(560 * scale), int(92 * scale)
    h = int(56 * scale) + rh * len(rows)
    d.rectangle([x, y, x + w, y + h], fill=PANEL)
    cx_t, cx_a = x + int(330 * scale), x + int(450 * scale)
    d.text((cx_t, y + int(16 * scale)), "TRUE", font=fh, fill=TEXT_2)
    d.text((cx_a, y + int(16 * scale)), "APP", font=fh, fill=app)
    for i, (lab, tv, av) in enumerate(rows):
        yy = y + int(56 * scale) + i * rh
        words = lab.split(" ")
        half = (len(words) + 1) // 2
        for j, part in enumerate([" ".join(words[:half]), " ".join(words[half:])]):
            d.text((x + int(28 * scale), yy + int((8 + j * 32) * scale)), part, font=fl, fill=TEXT)
        d.text((cx_t, yy), str(tv), font=fn, fill=TEXT)
        d.text((cx_a, yy), str(av), font=fn, fill=app)
    return w, h


def corner(pos, w, h):
    m = 48
    return {"br": (W - m - w, H - 90 - h), "bl": (m, H - m - h),   # br: clear of the mark
            "tr2": (W - m - w, 120),                   # under the HUD's camera tag
            "shop": (560, 120)}[pos]                   # MOT17-09: over the shop window


def file_of(name: str, files: bool) -> str | None:
    return f"configs/{name}.yaml" if files else None


def title_over(im: Image.Image) -> None:
    """16:9: the title over the moving picture, right of the store's doors, on a shade that
    leaves the people and the count clear."""
    ramp = Image.fromarray((np.linspace(0, 0.95, W) ** 1.2 * 255).astype("uint8")[None].repeat(H, 0))
    im.paste(Image.new("RGB", im.size, B.INK), (0, 0), ramp)
    title_lines(ImageDraw.Draw(im), 1010, 380, 118)


def title_lines(d, x, y, size) -> None:
    f = font("ExtraBold", size)
    for i, (ln, c) in enumerate(zip(TITLE, (TEXT, ACCENT))):
        d.text((x, y + int(i * size * 1.14)), ln, font=f, fill=c)


def close_lines(d, x, y, size) -> int:
    """The film's last words: how many streams the board held (results/bench_log.csv), large,
    then what that number is. Returns the width."""
    n, fn, fw = str(streams_held()), font("ExtraBold", size), font("SemiBold", int(size * 0.34))
    d.text((x, y), n, font=fn, fill=ACCENT)
    x1 = x + d.textlength(n, font=fn) + size * 0.22
    for i, ln in enumerate(CLOSE):
        d.text((x1, y + size * (0.20 + 0.44 * i)), ln, font=fw, fill=TEXT)
    return int(x1 - x + max(d.textlength(ln, font=fw) for ln in CLOSE))


def card_size(sc: Scene, spec, mot: bool, files=True):
    """The 16:9 card's size: the caption, and under it the true/app card on MOT17."""
    name, _, _, what, _ = spec
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    cw, ch = caption_card(probe, 0, 0, what, file_of(name, files))
    if not mot:
        return cw, ch
    tw_, th_ = truth_card(probe, 0, 0, truth_rows(sc, 0, 0.0))
    return max(cw, tw_), ch + 16 + th_


def wide(img, sc: Scene, spec, k, vt, mot: bool, at=None, files=True, say=None):
    """16:9: the card on the picture at `at` (its top-left; Scene.card_spot), else the
    scene's usual corner. say: "title" or "close" for the film's words in the card's place."""
    name, _, _, what, pos = spec
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    cw, ch = caption_card(probe, 0, 0, what, file_of(name, files))
    if mot:
        bw, bh = card_size(sc, spec, mot, files)
        x, y = at or corner(pos, bw, bh)
        caption_card(d, x, y, what, file_of(name, files), w=bw)
        truth_card(d, x, y + ch + 16, truth_rows(sc, k, vt))
    elif say == "title":
        title_over(im)
    elif say == "close":
        bw = close_lines(probe, 0, 0, 130) + 72
        x, y = W - 48 - bw, 120
        d.rectangle([x, y, x + bw, y + 190], fill=CARD)
        close_lines(d, x + 36, y + 12, 130)
    else:
        x, y = at or corner(pos, cw, ch)
        caption_card(d, x, y, what, file_of(name, files))
    ai_tag(im, 48, H - 48, name)
    return np.asarray(im)


def header(d, x, y, w, sc: Scene, what: str, name: str, scale=1.0, files=True) -> int:
    """Camera, scene title, what the rule does, and its file."""
    yy = y
    chip(d, x, yy, sc.cfg.camera, int(24 * scale))
    yy += int(58 * scale)
    ft, fw = font("ExtraBold", int(56 * scale)), font("SemiBold", int(30 * scale))
    for ln in wrap(d, sc.cfg.title, ft, w):
        d.text((x, yy), ln, font=ft, fill=TEXT)
        yy += int(68 * scale)
    yy += int(6 * scale)
    for ln in wrap(d, what.replace("\n", " "), fw, w):
        d.text((x, yy), ln, font=fw, fill=TEXT_2)
        yy += int(40 * scale)
    if files:
        chip(d, x, yy + int(12 * scale), f"configs/{name}.yaml", int(22 * scale))
        yy += int(12 * scale + 38 * scale + 12)
    return yy - y


def metrics_row(d, x, y, w, rows, scale=1.0) -> int:
    """The scene's numbers now, large, side by side (the HUD's own labels)."""
    rows = rows[:3]
    if not rows:
        return 0
    cw = w / len(rows)
    fl, fn = font("SemiBold", int(30 * scale)), font("ExtraBold", int(84 * scale))
    for i, (lab, val) in enumerate(rows):
        d.text((x + i * cw, y), lab, font=fl, fill=TEXT_2)
        d.text((x + i * cw, y + int(40 * scale)), val, font=fn, fill=TEXT)
    return int(140 * scale)


def info_h(sc, k, vt, mot, scale):
    return (int((56 + 92 * len(truth_rows(sc, k, vt))) * scale) if mot else int(140 * scale))


def shaped(shape, img, sc: Scene, spec, k, vt, mot: bool, files=True, say=None) -> np.ndarray:
    """4:3: the picture, then a band with the scene and its numbers. 4:5 and 9:16: the
    scene above the picture, its numbers below (inside the safe zone on 9:16). In the film
    the scene's words give way to the title at the start and to the closing line at the end."""
    name, _, _, what, _ = spec
    focus = FOCUS.get(name, 0.5)
    SW, SH = SIZES[shape]
    im = bg_canvas((SW, SH))
    d = ImageDraw.Draw(im)

    def numbers(x, y, w, scale):
        if mot:
            truth_card(d, x, y, truth_rows(sc, k, vt), scale, app=ACCENT)    # on the ground: copper
        else:
            metrics_row(d, x, y, w, sc.metrics[k], scale)

    def words(x, y, w, scale, big, band):
        """The scene's words, the title or the closing line at (x, y); band: the height the film
        keeps for them in every scene, so the picture never moves. Returns the height."""
        if say == "title":
            title_lines(d, x, y, big)
        elif say == "close":
            close_lines(d, x, y + (band or 0) // 6, min(big, int(w / 5.4)))
        else:
            h = header(d, x, y, w, sc, what, name, scale, files)
            return band or h
        return band

    if shape == "4x3":
        ph = 810
        paste_bgr(im, picture(img, SW, ph, focus), 0, 0)
        ai_tag(im, 40, ph - 24, name)
        words(40, ph + 18, 700, 0.74 if files else 0.84, 86, None if files else 230)    # the numbers start at x 770
        nw = 560
        numbers(SW - 110 - nw, ph + 30, nw, 0.85 if mot else 0.9)     # clear of the mark
        return np.asarray(im)
    if shape == "4x5":
        hh = words(40, 36, SW - 80, 0.85 if files else 1.1, 130, None if files else 300)
        ih = info_h(sc, k, vt, mot, 0.95)
        py = 36 + hh + 20
        ph = SH - py - ih - 56
        paste_bgr(im, picture(img, SW, ph, focus), 0, py)
        ai_tag(im, 40, py + ph - 24, name)
        numbers(40, py + ph + 28, SW - 80, 0.95)
        return np.asarray(im)
    x1, y1, x2, y2 = SAFE
    hh = words(x1, y1 + 10, x2 - x1, 0.95 if files else 1.0, 118, None if files else 300)
    ih = info_h(sc, k, vt, mot, 1.0)
    py = y1 + 10 + hh + 20
    ph = min(700, y2 - py - ih - 40)
    paste_bgr(im, picture(img, SW, ph, focus, cols=(x1, x2)), 0, py)
    ai_tag(im, x1, py + ph - 24, name)
    numbers(x1, py + ph + 28, x2 - x1, 1.0)
    return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["film", "stock", "mot17", "mot17-film"])
    ap.add_argument("--out", required=True, help="path prefix: <out>_<shape>.mp4")
    ap.add_argument("--shapes", default="16x9,4x3,4x5,9x16")
    ap.add_argument("--stills", help="folder for one PNG per scene and shape (9:16 with the "
                                     "safe zone drawn), to check the look")
    ap.add_argument("--only-stills", action="store_true", help="the stills, and no video")
    a = ap.parse_args()
    mot = a.which.startswith("mot17")
    film, files = a.which == "film", a.which in ("stock", "mot17")
    specs = {"film": FILM, "stock": STOCK, "mot17": MOT17, "mot17-film": MOT17}[a.which]
    shapes = a.shapes.split(",")
    enc = {} if a.only_stills else {s: Encoder(out_path(a.out, s), SIZES[s]) for s in shapes}
    shades = {s: BugShade() for s in shapes}
    for spec in specs:
        name, start, secs = spec[:3]
        sc = Scene(name, truth=mot, zones_only=a.which == "mot17-film")
        cw, ch = card_size(sc, spec, mot, files)
        at = corner(spec[4], cw, ch) if name in TAGS else sc.card_spot(start, secs, cw, ch, spec[4])
        cover = [(at[0], at[1], cw, ch)]                   # the people under the card get no label peeking out
        for sh in shades.values():         # a cut: choose the mark's shade afresh
            sh.reset()
        n = int(secs * FPS)
        keep = (30, int(n * 0.6), n - 20) if a.stills else ()
        for i in (keep if a.only_stills else range(n)):
            vt = start + i / FPS
            say = None
            if film and spec is specs[0] and i < TITLE_S * FPS:
                say = "title"
            elif film and spec is specs[-1] and i >= (secs - CLOSE_S) * FPS:
                say = "close"
            img, k = sc.frame(vt, cover=cover, osd=say != "title") if "16x9" in shapes else (None, 0)
            bare = None
            if set(shapes) - {"16x9"}:
                bare, k = sc.frame(vt, osd=False)
            if img is None and bare is None:
                break
            for s in shapes:
                fr = wide(img, sc, spec, k, vt, mot, at, files, say) if s == "16x9" else \
                    shaped(s, bare, sc, spec, k, vt, mot, files, say)
                fr = bug(fr, s, shades[s], ground=s != "16x9")   # the other shapes end on a band of ground
                if enc:
                    enc[s].write(fr)
                if i in keep:
                    os.makedirs(a.stills, exist_ok=True)
                    pic = show_safe(fr) if s == "9x16" else Image.fromarray(fr)
                    pic.save(os.path.join(a.stills, f"{s}_{name}_{i:03d}.png"))
    for e in enc.values():
        e.close()
    print("wrote", a.stills if a.only_stills else ", ".join(out_path(a.out, s) for s in shapes))


if __name__ == "__main__":
    main()
