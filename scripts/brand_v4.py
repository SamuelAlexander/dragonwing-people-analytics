"""Sam's brand (v4, petrol and copper, since 2026-12-14) for the media renderers, imported
live from the author's studio folder: its tokens (colors, the mark), grounds, layouts and
fine.py (everything drawn on footage). The app itself (people_app.py, hud.py) never needs it.

    from brand_v4 import T, F, ground, draw_scene
    canvas = ground((1440, 1080))             # a brand ground (never over footage), Pillow RGB
    pic = draw_scene(frame, monitor.scene(), camera="CAM 01", clock="00:00:12")

draw_scene() draws the app's own scene (scene.py's PeopleMonitor.scene(), the same dict
hud.py draws on the board) with fine.Overlay, in the brand's states (brand skill, States:
amber while a timer runs, red once the app raises an alert, one solid chip a frame):
  - a zone: the aqua band with its fading tint; red while it is over its capacity (the app
    raises over_capacity)
  - a counting line: aqua, an open square at each end, an arrow the way that counts as "in";
    red while it flashes (two through together: tailgate) or is over its capacity
  - a person in a zone with a dwell limit: their timer runs towards it, so an amber box and
    amber figures; past the limit (the app raises dwell_over) a red box, and the longest
    such stay gets the frame's one solid chip, "Over m:ss"
  - a person in a zone without a limit: an azure box and their time there in bone (a
    measurement no alert can follow, so it stays calm)
  - a person in a line scene: an azure box (the line counts them); anyone else is "seen":
    bone corner ticks, at most three sets a frame
  - the zone and line tags (their counts) beside their geometry, moved to the nearest spot
    clear of the people and their labels; the camera, title, clock and the scene's numbers
    on fixed ink plates top left (osd=True)

The folder is $STUDIO/brand (STUDIO defaults to ~/Projects/studio; BRAND_DIR names the
brand folder itself). Without it the media renderers stop with a message.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image


def _brand_dir() -> str:
    d = os.environ.get("BRAND_DIR") or os.path.join(
        os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")), "brand")
    if not os.path.isfile(os.path.join(d, "tokens.py")):
        raise SystemExit(f"brand_v4: no brand folder at {d} (set STUDIO or BRAND_DIR)")
    return d


sys.path.insert(0, _brand_dir())
import fine as F  # noqa: E402
import layouts as L  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402

SEED = 3            # one per project: slides the grounds' lights along their edges (media/brand.json too)

# The colors the renderers use, by role (all from the tokens)
INK, PETROL, PETROL_LIT, TEAL = T.INK, T.PETROL, T.PETROL_LIT, T.TEAL
LINE, HAZE, TEXT, TEXT_2 = T.LINE, T.HAZE, T.TEXT, T.TEXT_2
ACCENT, LAGOON, SAGE = T.ACCENT, T.LAGOON, T.SAGE
AZURE, AQUA, SEEN = F.AZURE, F.AQUA, F.SEEN
WARN, ALERT, OK = T.WARN, T.ALERT, T.OK

_GROUND: dict = {}
_TAG_AT: dict = {}      # where each tag sat in the frame before: it stays there while that is clear (no jitter in video)


def ground(size, name: str = "low") -> Image.Image:
    """A brand ground (never over footage): a fresh Pillow RGB copy, cached per size."""
    key = (tuple(size), name)
    if key not in _GROUND:
        _GROUND[key] = T.ground(tuple(size), name, seed=SEED).convert("RGB")
    return _GROUND[key].copy()


def font(weight: str, size: int):
    return typo.font(weight, size)


def mss(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 60}:{s % 60:02d}"


def _arrow(o, a, b, in_dir, col, s):
    """An arrow from the line's middle, the way that counts as "in" (open head, 4 px)."""
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx, dy = in_dir
    L_, hw = 46 * s, 13 * s
    tip = (mx + dx * L_, my + dy * L_)
    base = (mx + dx * (L_ - 16 * s), my + dy * (L_ - 16 * s))
    o.path([(mx, my), tip], col, 4.0, busy=True)
    o.path([(base[0] - dy * hw, base[1] + dx * hw), tip, (base[0] + dy * hw, base[1] - dx * hw)], col, 4.0)


def _hit_area(r, q, gap=0.0):
    """Overlap area of two (x, y, w, h) rects, each grown by gap."""
    w = min(r[0] + r[2], q[0] + q[2]) - max(r[0], q[0]) + gap
    h = min(r[1] + r[3], q[1] + q[3]) - max(r[1], q[1]) + gap
    return max(0.0, w) * max(0.0, h)


def person_state(p) -> str:
    """The brand's state for one person (brand skill, States): "alert" once their stay has
    passed the zone's dwell limit (scene.py raises dwell_over), "warn" while a timer runs
    towards that limit, "stay" in a zone with no limit (their time there, a measurement:
    calm), "line" in a line scene (counted), "seen" otherwise."""
    if p["zone"] is None:
        return "seen"
    if p["over"]:
        return "alert"
    return "warn" if p.get("limit") else "stay"


def draw_scene(img: Image.Image, scene: dict, camera: str = "", clock: str | None = None,
               osd: bool = True, s: float | None = None, window=None, tags: bool = True,
               chips: bool = True, extra=None, geo=None, cover=(), avoid=()) -> Image.Image:
    """The app's scene on a clean frame (Pillow RGB, any size; boxes are normalized).
    s: stroke scale (default width / 1600; larger for a frame shown small, such as a wall
    tile). window: draw for that crop (frame px), returns the crop. extra(o, W, H): a hook
    to add marks before render (a trail). geo=(ox, oy, sx, sy): img is a crop of the camera
    frame, normalized (x, y) lands at (x * sx - ox, y * sy - oy). cover: rects (x, y, w, h,
    frame px) a caller will draw a card over: the tags keep off them, and a person whose
    label would land under one gets none. avoid: rects (frame px) only the tags keep off,
    such as marks a caller draws afterwards."""
    W, H = img.size
    o = F.Overlay(img, s, window)
    k = o.s
    ox_, oy_, sx, sy = geo or (0, 0, W, H)
    P = lambda x, y: (x * sx - ox_, y * sy - oy_)        # noqa: E731
    cover = [tuple(c) for c in cover]
    # one solid chip a frame, for the alert a viewer must find first: the longest stay past
    # its limit, else a line's tailgate or capacity, else a zone over its capacity
    over = [p for p in scene["people"] if person_state(p) == "alert"]
    solid_for = ("person", max(over, key=lambda p: p["stay"])["id"]) if over and chips else None
    if solid_for is None:
        hot = next((ln["name"] for ln in scene["lines"] if ln["flash"] or ln["over"]), None)
        full = next((z["name"] for z in scene["zones"] if z["over"]), None)
        solid_for = ("line", hot) if hot else (("zone", full) if full else None)

    for z in scene["zones"]:
        o.zone([P(x, y) for x, y in z["polygon"]], ALERT if z["over"] else AQUA)
    for ln in scene["lines"]:
        col = ALERT if (ln["flash"] or ln["over"]) else AQUA
        a, b = P(*ln["a"]), P(*ln["b"])
        o.count_line(a, b, col)
        _arrow(o, a, b, ln["in_dir"], col, k)
    counted_scene = bool(scene["lines"])
    off = F.BOX / 2 * k
    obst = [tuple(r) for r in avoid]                    # frame px: people, their labels and the lines, which the tags keep off
    for ln in scene["lines"]:
        (ax, ay), (bx_, by_) = P(*ln["a"]), P(*ln["b"])
        for i in range(25):
            q = i / 24
            obst.append((ax + (bx_ - ax) * q - 4 * k, ay + (by_ - ay) * q - 4 * k, 8 * k, 8 * k))
        mx, my = (ax + bx_) / 2, (ay + by_) / 2                     # and its arrow
        dx, dy = ln["in_dir"]
        tx, ty = mx + dx * 46 * k, my + dy * 46 * k
        obst.append((min(mx, tx) - 14 * k, min(my, ty) - 14 * k, abs(tx - mx) + 28 * k, abs(ty - my) + 28 * k))
    for p in scene["people"]:
        bx = p["box"]
        b = P(bx.x, bx.y) + (bx.w * sx, bx.h * sy)
        st = person_state(p)
        obst.append(b)
        if st == "seen":
            if counted_scene:
                o.box(b, AZURE)
            else:
                o.ticks(b)
            continue
        col = {"alert": ALERT, "warn": WARN, "stay": AZURE}[st]
        o.box(b, col)
        if not chips:
            continue
        solid = solid_for == ("person", p["id"])
        if solid:
            parts, size = [("Over", "Bold", INK), (mss(p["stay"]), "Bold", INK)], F.HEAD
        else:
            parts, size = [(mss(p["stay"]), "Bold", WARN if st == "warn" else TEXT)], F.LABEL
        w, h, *_ = o._size(F.Overlay._parts(parts), round(size * k), None)
        lab = (b[0] - off, b[1] - off - h, w, h)
        if any(_hit_area(lab, c) or _hit_area(b, c) > 0.5 * b[2] * b[3] for c in cover):
            continue                                    # under a caller's card: no label peeking out
        obst.append(lab)
        o.chip(b[0] - off, b[1] - off, parts, solid=F.ALERT if solid else None, size=size, box=b)
    placed = list(cover)                                # plates already set (frame px)
    e = 28 * k
    ox, oy = (window[0], window[1]) if window else (0, 0)
    Wv, Hv = (window[2] - window[0], window[3] - window[1]) if window else (W, H)

    def fit(x, y, w, h):
        return min(max(ox + e, x), ox + Wv - w - e), min(max(oy + e, y), oy + Hv - h - e)

    def plate(x, y_top, parts, size, swatch=None, solid=None):
        """A fixed plate with its top-left at (x, y_top) (frame px), inside the edge margin."""
        w, h, *_ = o._size(F.Overlay._parts(parts), round(size * k), swatch)
        x, y_top = fit(x, y_top, w, h)
        placed.append((x, y_top, w, h))
        o.chip(x, y_top, parts, size=size, fixed=True, under=True, swatch=swatch, solid=solid)
        return w, h

    def tag(anchors, parts, size, swatch=None, solid=None, name=""):
        """A zone's or line's tag: at the first anchor (its top-left, frame px) when that
        is clear of the people, their labels and the plates already set; else where it sat
        in the frame before, if that is still clear; else the nearest clear spot round an
        anchor; the least covered spot when none is clear."""
        w, h, *_ = o._size(F.Overlay._parts(parts), round(size * k), swatch)
        gap, step = 6 * k, 0.5 * h

        def cost(x, y):
            r = (x, y, w, h)
            return sum(_hit_area(r, q, gap) for q in placed) * 50 + sum(_hit_area(r, q, gap) for q in obst)

        key_ = (scene["title"], name, W, H, window, osd, tuple(cover))
        x0, y0 = fit(*anchors[0], w, h)
        last = _TAG_AT.get(key_)
        if cost(x0, y0) == 0:
            best = (None, x0, y0)
        elif last is not None and abs(last[0] - x0) < 12 * h and abs(last[1] - y0) < 12 * h and cost(*fit(*last, w, h)) == 0:
            best = (None,) + fit(*last, w, h)
        else:
            best = None
        for ai, (ax, ay) in enumerate(anchors if best is None else ()):
            for dy in range(-10, 7):
                for dx in range(-8, 9):
                    x, y = fit(ax + dx * step * 2, ay + dy * step, w, h)
                    c = cost(x, y)
                    dist = abs(x - ax) + abs(y - ay) * 1.5 + ai * 2 * h
                    key = (c > 0, c, dist)
                    if best is None or key < best[0]:
                        best = (key, x, y)
        _, x, y = best
        _TAG_AT[key_] = (x, y)
        placed.append((x, y, w, h))
        o.chip(x, y, parts, size=size, fixed=True, under=True, swatch=swatch, solid=solid)

    if osd:
        size = 22
        rows = []
        for z in scene["zones"]:
            r = []
            for kk, v in z["metrics"]:
                r += [(kk, "SemiBold", TEXT_2), (v, "Bold", TEXT)]
            rows.append(r)
        for ln in scene["lines"]:
            r = [(ln["label"], "SemiBold", TEXT)]
            for kk, v in ln["metrics"]:
                r += [(kk, "SemiBold", TEXT_2), (v, "Bold", TEXT)]
            rows.append(r)
        y = oy + e
        _, h = plate(ox + e, y, [(scene["title"], "Bold", TEXT)], size + 4)
        y += h + 4 * k
        for r in rows:
            _, h = plate(ox + e, y, r, size)
            y += h + 4 * k
        right = [(camera, "SemiBold", TEXT)] + ([(clock, "SemiBold", TEXT_2)] if clock else [])
        plate(ox + Wv, oy + e, right, size)                     # clamped to the right margin
    if tags:
        for z in scene["zones"]:
            top = min(z["polygon"], key=lambda q: (q[1], q[0]))
            x, y = P(*top)
            parts = [(z["label"], "SemiBold", TEXT), (str(z["count"]), "Bold", TEXT)]
            if solid_for == ("zone", z["name"]):
                parts = [(z["label"], "Bold", INK), (str(z["count"]), "Bold", INK), ("over capacity", "Bold", INK)]
                h = o._size(F.Overlay._parts(parts), round(F.HEAD * k), None)[1]
                tag([(x, y - 6 * k - h)], parts, F.HEAD, solid=F.ALERT, name=z["name"])
                continue
            sw = ALERT if z["over"] else AQUA
            h = o._size(F.Overlay._parts(parts), round(F.LABEL * k), sw)[1]
            tag([(x, y - 6 * k - h)], parts, F.LABEL, swatch=sw, name=z["name"])
        for ln in scene["lines"]:
            a, b = P(*ln["a"]), P(*ln["b"])
            lo, hi = (a, b) if a[0] <= b[0] else (b, a)
            c = dict(ln["metrics"])
            hot = ln["flash"] or ln["over"]
            parts = [(ln["label"], "SemiBold", TEXT), ("In", "SemiBold", TEXT_2), (c["In"], "Bold", TEXT),
                     ("Out", "SemiBold", TEXT_2), (c["Out"], "Bold", TEXT)]
            size, sw, solid = F.LABEL, (ALERT if hot else AQUA), None
            if solid_for == ("line", ln["name"]):
                parts = ([(ln["note"], "Bold", INK)] if ln.get("note") else
                         [(ln["label"], "Bold", INK), ("over capacity", "Bold", INK)])
                size, sw, solid = F.HEAD, None, F.ALERT
            elif ln.get("note"):
                parts.append((ln["note"], "Bold", TEXT))
            w, h, *_ = o._size(F.Overlay._parts(parts), round(size * k), sw)
            g = 10 * k
            # above the line's left end, else above its right end (the tag's right edge on it), else below either
            tag([(lo[0], lo[1] - g - h), (hi[0] - w, hi[1] - g - h), (lo[0], lo[1] + g), (hi[0] - w, hi[1] + g)],
                parts, size, swatch=sw, solid=solid, name="line:" + ln["name"])
    if extra:
        extra(o, W, H)
    return o.render()


def bgr_to_pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(a[:, :, ::-1]))


def pil_to_bgr(im: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])


# ---------------------------------------------------------------- README charts
def chart_lines(series, title, caption, foot, xlabel="", size=(1600, 900), yfmt="{:.0f}",
                xticks=None, xfmt="{:g}", step=False, points=True, ref=None, values=False, ymin=0):
    """The brand's line chart (layouts.lines, the `lines` kind of render.py) with what these
    charts need beyond it: x ticks at chosen values (xticks), step lines for a count per
    frame (step=True, no point marks), a labeled horizontal reference line in haze
    (ref=(y, "label")), each point's value beside it (values=True), and a y axis that starts
    at ymin. series: [(name, [(x, y), ...])], the first in copper, then bone, lagoon, sage."""
    from PIL import ImageDraw
    W, H = size
    u = L._u(W, H)
    p = L.pal(False)
    cols = T.SERIES
    put, width, CAP = typo.put, typo.width, typo.CAP
    img = T.ground(size, "low", seed=SEED).convert("RGB")
    SS = 2
    m = round(W * 0.0525)
    d = ImageDraw.Draw(img)
    top = L._chart_head(d, W, H, m, None, [title], caption, p)
    bottom, fy = L._chart_foot(d, W, H, m, foot, p)
    ts, es = round(L.CHART_TICK * u), round(L.CHART_NAME * u)
    allx = sorted({x for _, pts in series for x, _ in pts})
    xs = xticks or allx
    x_lo, x_hi = min(allx[0], xs[0]), max(allx[-1], xs[-1])
    ymax = max([y for _, pts in series for _, y in pts] + ([ref[0]] if ref else []))
    stp = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100) if (ymax - ymin) / s <= 5)
    ticks = [ymin + i * stp for i in range(int((ymax - ymin) / stp) + 2)]
    if ticks[-2] >= ymax:
        ticks = ticks[:-1]
    x = m                                            # the legend under the caption: a line swatch, the name in its color
    top += 56 * u
    for (nm, _), c in zip(series, cols):
        d.rectangle((x, top - CAP * es / 2 - 2 * u, x + 40 * u, top - CAP * es / 2 + 2 * u), fill=c)
        if points:
            d.rectangle((x + 13 * u, top - CAP * es / 2 - 7 * u, x + 27 * u, top - CAP * es / 2 + 7 * u), fill=c)
        x += 52 * u + put(d, (x + 52 * u, top), nm, "SemiBold", es, fill=c) + 48 * u
    px0 = m + max(width(yfmt.format(v), "SemiBold", ts, tab=True) for v in ticks) + 18 * u
    px1 = W - m - (60 * u if values else 0)
    py0, py1 = top + 58 * u, bottom - 100 * u
    X = lambda v: px0 + 16 * u + (px1 - px0 - 16 * u) * (v - x_lo) / (x_hi - x_lo)          # noqa: E731
    Y = lambda v: py1 - (py1 - py0) * (v - ticks[0]) / (ticks[-1] - ticks[0])                # noqa: E731
    for v in ticks:
        L.hair(d, px0, Y(v), px1, p["line"], w=1)
        put(d, (px0 - 18 * u, Y(v) + CAP * ts / 2), yfmt.format(v), "SemiBold", ts, fill=p["text2"], anchor="rs", tab=True)
    for v in xs:
        put(d, (X(v), py1 + 22 * u + CAP * ts), xfmt.format(v), "SemiBold", ts, fill=p["text2"], anchor="ms", tab=True)
    if xlabel:
        put(d, (px1, py1 + 22 * u + CAP * ts + 38 * u), xlabel, "SemiBold", ts, fill=p["text2"], anchor="rs")
    if ref:                                          # a reference line: 2 px haze, dashed, named under its left end
        y = Y(ref[0])
        for x0 in range(round(px0 + 16 * u), round(px1), round(24 * u)):
            d.rectangle((x0, round(y - u), min(px1, x0 + 12 * u), round(y + u)), fill=T.HAZE)
        put(d, (px0 + 24 * u, y + 14 * u + CAP * ts), ref[1], "SemiBold", ts, fill=p["text2"])
    big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    db = ImageDraw.Draw(big)
    lw, q = round(3 * u * SS), 5.5 * u * SS
    for (nm, pts), c in reversed(list(zip(series, cols))):
        pts = sorted(pts)
        if step:
            pp = []
            for i, (x_, y_) in enumerate(pts):
                if i:
                    pp.append((X(x_) * SS, Y(pts[i - 1][1]) * SS))
                pp.append((X(x_) * SS, Y(y_) * SS))
        else:
            pp = [(X(x_) * SS, Y(y_) * SS) for x_, y_ in pts]
        if len(pp) > 1:
            db.line(pp, fill=c + (255,), width=lw, joint="curve")
        if points:
            for x_, y_ in pp:
                db.rectangle((x_ - q, y_ - q, x_ + q, y_ + q), fill=c + (255,))
    lay = big.resize((W, H), Image.LANCZOS)
    img.paste(lay, (0, 0), lay)
    d = ImageDraw.Draw(img)
    if values:
        for (nm, pts), c in zip(series, cols):
            for x_, y_ in pts:
                ly = Y(y_) - 14 * u
                if ref and ly - CAP * ts - 6 * u < Y(ref[0]) < ly + 6 * u:    # not on the reference line
                    ly = Y(y_) + 14 * u + CAP * ts
                put(d, (X(x_) + 12 * u, ly), f"{y_:.1f}", "SemiBold", ts, fill=c, tab=True)
    L._sheet_mark(img, W, m, fy, False)
    return img
