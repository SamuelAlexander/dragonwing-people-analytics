"""Overlay renderer: draws a people-analytics scene as a transparent layer.

The video never passes through here. The layer (BGRA, straight alpha) is composited
over the frame on the GPU by qtivcomposer, or blended on the CPU with `blend()` for
stills. Straight alpha darkens antialiased edges drawn on a transparent canvas, so text
always sits on an opaque panel or label, and every antialiased stroke is drawn over a
dark outline first (which also keeps boxes legible on bright scenes).

Look (Sam's brand v4, the footage set from brand/fine.py; square corners, Montserrat):
  - on-screen display (OSD): top left, the scene's title and its numbers (people in
    each zone, estimated wait, ins and outs) on ink plates; top right, camera and clock.
  - geometry: zones as a solid aqua band along the edge over a light aqua wash, lines in
    aqua with an arrow showing which way counts as "in"; each with a small ink tag. Red
    when the app raises an alert for it (over_capacity, tailgate); a tailgate also gets the
    frame's solid red chip under the line, unless a long stay has it.
  - people: outside every zone, "seen": bone corner ticks, at most three sets a frame;
    inside a zone with no dwell limit, azure with the time they have been there (bone);
    inside one with a limit, amber while the timer runs (the tag's bar filling towards the
    limit), and red past it (the app raises dwell_over): a box 1.5 x the stroke, and the
    longest such stay gets the frame's one solid red chip, "Over m:ss".
The media renderers draw the same scene with the studio's fine.Overlay (brand_v4.py).

    hud = Hud(1920, 1080)
    layer = hud.render(monitor.scene(), clock="12:04:31")
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "fonts")
FONTS = {"bold": "Montserrat-Bold.ttf", "semi": "Montserrat-SemiBold.ttf"}

# Palette, RGB (brand v4: the footage set and the three states; studio brand/fine.py)
WHITE = (242, 244, 238)       # bone: a person the app sees outside every zone
INK = (13, 23, 21)            # #0D1715 outlines and label plates
PANEL = INK                   # panels and labels: opaque ink plates
LINE = (49, 74, 69)           # #314A45 dividers, the empty part of a tag's bar
TEXT = (242, 244, 238)        # #F2F4EE bone
GREY = (172, 190, 185)        # #ACBEB9 secondary text
BLUE = (30, 158, 255)         # #1E9EFF azure: a person in a zone (the name is the v1 one)
BLUE_LINE = (84, 220, 232)    # #54DCE8 aqua: zones and counting lines
ZONE_FILL = 0.14              # zone wash opacity, under the solid band along the edge
AMBER = (250, 202, 52)        # #FACA34 warn: a timer running towards its limit
RED = (240, 52, 58)           # #F0343A alert: strokes, borders, text on dark
RED_FILL = (178, 24, 32)      # #B21820 alert behind bone text
GREEN = (78, 214, 140)        # #4ED68C all clear
AMBER_TEXT, GREEN_TEXT = AMBER, GREEN   # older names, same colors on dark


def _bgra(rgb, a: float = 1.0) -> tuple:
    """Straight-alpha BGRA color (what qtivcomposer blends)."""
    r, g, b = rgb
    return (b, g, r, 255 * a)


def _mss(secs: float) -> str:
    s = max(0, int(secs))
    return f"{s // 60}:{s % 60:02d}"


class _Text:
    """TrueType text: OpenCV's FreeType module (in the QIM SDK container), or Pillow
    where OpenCV was built without it (handy for rendering stills on a laptop)."""

    def __init__(self, path: str):
        self.ft = None
        if hasattr(cv2, "freetype"):
            self.ft = cv2.freetype.createFreeType2()
            self.ft.loadFontData(path, 0)
        else:
            from PIL import ImageFont
            self.path, self.ImageFont, self.cache = path, ImageFont, {}

    def _pil(self, size):
        if size not in self.cache:
            self.cache[size] = self.ImageFont.truetype(self.path, size)
        return self.cache[size]

    def width(self, text: str, size: int) -> int:
        if self.ft:
            return self.ft.getTextSize(text, size, -1)[0][0]
        return int(self._pil(size).getlength(text))

    def cap(self, size: int) -> int:
        if self.ft:
            return self.ft.getTextSize("H", size, -1)[0][1]
        b = self._pil(size).getbbox("H")
        return b[3] - b[1]

    def put(self, img, text, x, base, size, rgb):
        """Draw onto an opaque area of the BGRA layer, baseline at `base`."""
        if self.ft:
            self.ft.putText(img, text, (int(x), int(base)), size, _bgra(rgb), -1,
                            cv2.LINE_AA, True)
            return
        from PIL import Image, ImageDraw
        font = self._pil(size)
        l, t, r, b = font.getbbox(text, anchor="ls")
        x0, y0 = int(x) + l, int(base) + t
        w, h = r - l, b - t
        H, W = img.shape[:2]
        if w <= 0 or h <= 0 or x0 >= W or y0 >= H:
            return
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).text((-l, -t), text, font=font, fill=255, anchor="ls")
        m = np.asarray(mask, np.float32)[:, :, None] / 255.0
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(W, x0 + w), min(H, y0 + h)
        m = m[ya - y0:yb - y0, xa - x0:xb - x0]
        roi = img[ya:yb, xa:xb, :3].astype(np.float32)
        col = np.array(_bgra(rgb)[:3], np.float32)
        img[ya:yb, xa:xb, :3] = (roi * (1 - m) + col * m).astype(np.uint8)


class Hud:
    def __init__(self, width: int, height: int, font_dir: str = FONT_DIR, camera: str = "CAM 01",
                 osd: bool = True):
        self.w, self.h = width, height
        self.camera = camera
        self.osd = osd                             # False: objects only (multi-camera tiles)
        self.u = max(height, 720) / 1080           # 1 unit = 1 px at 1080p
        self.buf = np.zeros((height, width, 4), np.uint8)
        self._dirty: list[tuple[int, int, int, int]] = []
        self._prev: list[tuple[int, int, int, int]] = []
        self.text = {k: _Text(os.path.join(font_dir, v)) for k, v in FONTS.items()}
        self.base: np.ndarray | None = None        # static zone fills
        self._base_state: tuple = ()

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    # ----------------------------------------------------------------- dirty rects
    def mark(self, x1, y1, x2, y2, pad=6):
        """Remember a drawn region: only these are cleared next frame."""
        p = self.px(pad)
        x1, y1 = max(0, int(min(x1, x2)) - p), max(0, int(min(y1, y2)) - p)
        x2, y2 = min(self.w, int(max(x1, x2)) + p + 1), min(self.h, int(max(y1, y2)) + p + 1)
        if x2 > x1 and y2 > y1:
            self._dirty.append((x1, y1, x2, y2))

    # ----------------------------------------------------------------- objects
    def box(self, img, x1, y1, x2, y2, rgb, t, a=1.0):
        """Square box: a dark outline, then the colored stroke on top of it."""
        self.mark(x1, y1, x2, y2, t + 6)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(INK, 0.55 * a), t + 2 * self.px(1.5), cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(rgb, a), t, cv2.LINE_AA)

    @staticmethod
    def _rrect(img, x1, y1, x2, y2, r, color, t):
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
        for (cx, cy), ang in (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270),
                              ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90)):
            cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, t, cv2.LINE_AA)

    def label(self, img, x, y_bottom, text, fg, bg, bar=None, bar_rgb=None, bg_a=0.92,
              avoid=False):
        """Square label whose bottom-left corner sits at (x, y_bottom). `bar` (0..1)
        draws that share of a progress bar along its bottom edge: the countdown.
        `avoid`: a zone or line tag; it moves up until it clears the tags placed so far
        this frame, so a line drawn along a zone edge doesn't hide the zone's count."""
        size = max(15, self.px(24))
        padx, pady = self.px(11), self.px(9)
        ch = self.text["semi"].cap(size)
        w = padx + self.text["semi"].width(text, size) + padx
        bh = self.px(5) if bar is not None else 0
        h = ch + 2 * pady + bh
        x1 = int(min(max(0, x), self.w - w - 1))
        y2 = int(min(max(h, y_bottom), self.h - 1))
        x2 = x1 + w
        if avoid:
            gap = self.px(4)
            while y2 - h > 0 and any(x1 < bx2 and bx1 < x2 and y2 - h < by2 + gap and by1 - gap < y2
                                     for bx1, by1, bx2, by2 in self._tags):
                y2 = min(by1 for bx1, by1, bx2, by2 in self._tags
                         if x1 < bx2 and bx1 < x2 and y2 - h < by2 + gap and by1 - gap < y2) - gap
            y2 = max(h, y2)
            self._tags.append((x1, y2 - h, x2, y2))
        y1 = y2 - h
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(bg, bg_a), -1)
        if bar is not None:
            cv2.rectangle(img, (x1, y2 - bh), (x2, y2), _bgra(LINE), -1)
            if bar > 0:
                cv2.rectangle(img, (x1, y2 - bh), (x1 + int(w * min(1.0, bar)), y2), _bgra(bar_rgb), -1)
        self.text["semi"].put(img, text, x1 + padx, y1 + pady + ch, size, fg)
        return x1, y1, x2, y2

    def ticks(self, img, x1, y1, x2, y2, t):
        """Seen, nothing to report: four short bone corner ticks over a dark outline."""
        n = max(self.px(8), int(0.18 * min(x2 - x1, y2 - y1)))
        self.mark(x1, y1, x2, y2, t + 6)
        segs = []
        for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            segs += [((cx, cy), (cx + sx * n, cy)), ((cx, cy), (cx, cy + sy * n))]
        for col, w in ((_bgra(INK, 0.55), t + 2 * self.px(1.5)), (_bgra(WHITE, 0.85), t)):
            for a, b in segs:
                cv2.line(img, a, b, col, w, cv2.LINE_AA)

    @staticmethod
    def _seen(boxes, most=3):
        """The tick sets to draw: the most isolated boxes first (fewest others overlapping),
        then the tallest, at most `most` (in a busy frame fewer sets read better)."""
        def overlaps(b):
            return sum(1 for o in boxes if o is not b and b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3])
        return sorted(boxes, key=lambda b: (overlaps(b), -(b[3] - b[1])))[:most]

    def solid(self, img, x, y, text, below=False):
        """The frame's one alert chip: red fill behind bone Bold text, a 2 px bright red frame.
        Its bottom-left corner sits at (x, y); below: its top-left corner, if it fits there."""
        size = max(18, self.px(32))
        padx, pady = self.px(14), self.px(11)
        ch = self.text["bold"].cap(size)
        w = padx + self.text["bold"].width(text, size) + padx
        h = ch + 2 * pady
        x1 = int(min(max(0, x), self.w - w - 1))
        y2 = int(min(max(h, y + h if below else y), self.h - 1))
        x2, y1 = x1 + w, y2 - h
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(RED_FILL), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(RED), self.px(2))
        self.text["bold"].put(img, text, x1 + padx, y1 + pady + ch, size, TEXT)
        self._tags.append((x1, y1, x2, y2))

    def line(self, img, p, q, rgb, t):
        self.mark(min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]), t + 6)
        cv2.line(img, p, q, _bgra(INK, 0.55), t + 2 * self.px(1.5), cv2.LINE_AA)
        cv2.line(img, p, q, _bgra(rgb), t, cv2.LINE_AA)

    def _xyxy(self, b):
        return (int(b.x * self.w), int(b.y * self.h),
                int((b.x + b.w) * self.w), int((b.y + b.h) * self.h))

    # ----------------------------------------------------------------- geometry
    def _pts(self, poly):
        return np.array([(int(x * self.w), int(y * self.h)) for x, y in poly], np.int32)

    def _base_layer(self, scene: dict) -> np.ndarray:
        """Zone fills, a light wash in each zone's color (aqua, red when over its
        limit) so the area reads at a glance and everything under it stays legible.
        Drawn once per zone state; every frame restores from this copy."""
        base = np.zeros_like(self.buf)
        for z in scene["zones"]:
            fill = base.copy()
            cv2.fillPoly(fill, [self._pts(z["polygon"])], _bgra(RED if z["over"] else BLUE_LINE, 1.0),
                         cv2.LINE_AA)
            base = np.where(fill[:, :, 3:4] > 0,
                            (fill * np.array([1, 1, 1, ZONE_FILL])).astype(np.uint8), base)
        return base

    def _zone(self, img, z):
        pts = self._pts(z["polygon"])
        rgb = RED if z["over"] else BLUE_LINE
        t = self.px(6)                         # the solid band along the zone's edge
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        self.mark(x1, y1, x2, y2, t + 6)
        cv2.polylines(img, [pts], True, _bgra(INK, 0.55), t + 2 * self.px(1.5), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, _bgra(rgb), t, cv2.LINE_AA)
        top = min(pts.tolist(), key=lambda p: (p[1], p[0]))
        self._pending.append((top[0], top[1] - t, f"{z['label']}  {z['count']}", TEXT, PANEL))

    def _line(self, img, ln):
        p = (int(ln["a"][0] * self.w), int(ln["a"][1] * self.h))
        q = (int(ln["b"][0] * self.w), int(ln["b"][1] * self.h))
        rgb = RED if ln["flash"] or ln["over"] else BLUE_LINE
        self.line(img, p, q, rgb, self.px(5))
        # arrow from the middle of the line, pointing the way that counts as "in"
        mx, my = (p[0] + q[0]) // 2, (p[1] + q[1]) // 2
        dx, dy = ln["in_dir"]
        L, hw = self.px(46), self.px(14)
        tip = (int(mx + dx * L), int(my + dy * L))
        base = (mx + dx * (L - self.px(20)), my + dy * (L - self.px(20)))
        tri = np.array([tip, (int(base[0] - dy * hw), int(base[1] + dx * hw)),
                        (int(base[0] + dy * hw), int(base[1] - dx * hw))], np.int32)
        self.line(img, (mx, my), (int(base[0]), int(base[1])), rgb, self.px(4))
        self.mark(tri[:, 0].min(), tri[:, 1].min(), tri[:, 0].max(), tri[:, 1].max(), 6)
        cv2.fillPoly(img, [tri], _bgra(INK, 0.55), cv2.LINE_AA)
        cv2.polylines(img, [tri], True, _bgra(INK, 0.55), self.px(3), cv2.LINE_AA)
        cv2.fillPoly(img, [tri], _bgra(rgb), cv2.LINE_AA)
        c = {k: v for k, v in ln["metrics"]}
        text = f"{ln['label']}  In {c['In']}  Out {c['Out']}"
        lx, ly = (p if p[0] <= q[0] else q)
        if ln.get("note"):
            self._notes.append((lx, max(p[1], q[1]) + self.px(14), ln["note"]))
        self._pending.append((lx, ly - self.px(10), text, TEXT, PANEL))

    # ----------------------------------------------------------------- scene
    def render(self, scene: dict, clock: str | None = None, hints=None) -> np.ndarray:
        img = self.buf
        state = tuple(bool(z["over"]) for z in scene["zones"])
        if self.base is None or state != self._base_state:
            self.base, self._base_state = self._base_layer(scene), state
            img[:] = self.base
            self._prev = []
        for x1, y1, x2, y2 in self._prev:              # restore last frame's drawing
            img[y1:y2, x1:x2] = self.base[y1:y2, x1:x2]
        self._dirty = []
        self._tags: list[tuple[int, int, int, int]] = []
        self._pending: list[tuple] = []                # zone and line tags, drawn last
        self._notes: list[tuple] = []                  # line alerts (two through together)
        stroke = self.px(3)

        for z in scene["zones"]:
            self._zone(img, z)
        for ln in scene["lines"]:
            self._line(img, ln)

        seen = [self._xyxy(p["box"]) for p in scene["people"] if p["zone"] is None]
        for x1, y1, x2, y2 in self._seen(seen):
            self.ticks(img, x1, y1, x2, y2, max(1, self.px(2)))
        over = [p for p in scene["people"] if p["zone"] is not None and p["over"]]
        first = max(over, key=lambda p: p["stay"]) if over else None
        for person in scene["people"]:
            if person["zone"] is None:
                continue
            x1, y1, x2, y2 = self._xyxy(person["box"])
            limit = person["limit"]
            if person["over"]:
                t = stroke * 3 // 2 + 1                  # the alert: the strongest stroke on the frame
                self.box(img, x1, y1, x2, y2, RED, t)
                if person is first:
                    self.solid(img, x1 - t, y1 - t, f"Over {_mss(person['stay'])}")
                else:
                    self.label(img, x1 - t, y1 - t, _mss(person["stay"]), TEXT, PANEL, bg_a=1.0)
                continue
            rgb = AMBER if limit else BLUE              # a timer running towards a limit: warn
            self.box(img, x1, y1, x2, y2, rgb, stroke)
            self.label(img, x1 - stroke, y1 - stroke, _mss(person["stay"]),
                       AMBER if limit else TEXT, PANEL,
                       bar=(person["stay"] / limit) if limit else None,
                       bar_rgb=AMBER, bg_a=0.92 if limit else 1.0)

        # The zone and line tags carry the counts, so they go on top of every stroke and
        # person tag, and clear each other.
        for x, y, text, fg, bg in self._pending:
            self.label(img, x, y, text, fg, bg, bg_a=1.0, avoid=True)
        for i, (x, y, text) in enumerate(self._notes):
            if i == 0 and first is None:
                self.solid(img, x, y, text, below=True)
            else:
                self.label(img, x, y - self.px(24), text, TEXT, PANEL, bg_a=1.0, avoid=True)

        if self.osd:
            self._osd(img, scene, clock)
            if hints:
                self._hints(img, hints)
        self._prev = list(self._dirty)
        return img

    def render_straight(self, scene: dict, clock: str | None = None, hints=None) -> np.ndarray:
        """Alias kept for the pipeline: the layer is straight alpha already."""
        return self.render(scene, clock, hints)

    # ----------------------------------------------------------------- OSD (square)
    def _panel(self, img, x1, y1, x2, y2, edge_rgb=None):
        self.mark(x1, y1, x2, y2, 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), _bgra(PANEL, 0.9), -1)
        if edge_rgb is not None:
            cv2.rectangle(img, (x1, y1), (x1 + self.px(6), y2), _bgra(edge_rgb), -1)

    def _osd(self, img, scene, clock):
        """Title, then one line per zone and per line: its name and its numbers."""
        rows = [z["metrics"] for z in scene["zones"]]
        rows += [[(ln["label"], "")] + ln["metrics"] for ln in scene["lines"]]
        alert = any(z["over"] for z in scene["zones"]) or \
            any(ln["flash"] or ln["over"] for ln in scene["lines"]) or \
            any(p["over"] for p in scene["people"])
        edge = None                                   # v4: no accent bar; the tags carry the state
        ts, ss = max(17, self.px(26)), max(15, self.px(22))
        tb, ts_ = self.text["bold"], self.text["semi"]
        padx, pady, gap = self.px(16), self.px(14), self.px(10)
        title = scene["title"]
        sep = self.px(22)

        def row_width(r):
            return sum(ts_.width(k, ss) + (self.px(8) + tb.width(v, ss) if v else 0)
                       for k, v in r) + sep * (len(r) - 1)
        w = self.px(6) + padx + max([tb.width(title, ts)] + [row_width(r) for r in rows]) + padx
        h = pady + tb.cap(ts) + sum(gap + ts_.cap(ss) for _ in rows) + pady
        x0, y0 = self.px(36), self.px(36)
        self._panel(img, x0, y0, x0 + w, y0 + h, edge)
        xb = x0 + self.px(6) + padx
        yb = y0 + pady + tb.cap(ts)
        tb.put(img, title, xb, yb, ts, TEXT)
        for r in rows:
            yb += gap + ts_.cap(ss)
            x = xb
            for k, v in r:
                ts_.put(img, k, x, yb, ss, GREY)
                x += ts_.width(k, ss)
                if v:
                    x += self.px(8)
                    tb.put(img, v, x, yb, ss, TEXT)
                    x += tb.width(v, ss)
                x += sep

        # top right: camera and clock
        cs = max(15, self.px(22))
        label = self.camera + (f"   {clock}" if clock else "")
        w2 = padx + ts_.width(label, cs) + padx
        h2 = ts_.cap(cs) + 2 * self.px(12)
        x2 = self.w - self.px(36) - w2
        self._panel(img, x2, y0, x2 + w2, y0 + h2)
        ts_.put(img, label, x2 + padx, y0 + self.px(12) + ts_.cap(cs), cs, TEXT)

    def _hints(self, img, hints):
        """Bottom-left key strip for the live app."""
        size = max(12, self.px(18))
        t = self.text["semi"]
        ch = t.cap(size)
        padx, gap, kp = self.px(12), self.px(18), self.px(7)
        h = ch + 2 * self.px(12)
        widths = [(t.width(k, size) + 2 * kp, t.width(d, size)) for k, d in hints]
        w = padx + sum(kw + self.px(8) + dw for kw, dw in widths) + gap * (len(hints) - 1) + padx
        x, y = self.px(36), self.h - self.px(36) - h
        self._panel(img, x, y, x + w, y + h)
        base = y + self.px(12) + ch
        x += padx
        for (k, d), (kw, dw) in zip(hints, widths):
            cv2.rectangle(img, (x, y + self.px(6)), (x + kw, y + h - self.px(6)), _bgra(TEXT), -1)
            t.put(img, k, x + kp, base, size, PANEL)
            x += kw + self.px(8)
            t.put(img, d, x, base, size, TEXT)
            x += dw + gap

    def _viewfinder(self, img):
        inset, L, t = self.px(16), self.px(36), self.px(3)
        W, H = self.w - 1, self.h - 1
        for (x, y, dx, dy) in ((inset, inset, 1, 1), (W - inset, inset, -1, 1),
                               (inset, H - inset, 1, -1), (W - inset, H - inset, -1, -1)):
            self.mark(min(x, x + dx * L), min(y, y + dy * L), max(x, x + dx * L), max(y, y + dy * L), 4)
            cv2.line(img, (x, y), (x + dx * L, y), _bgra(WHITE, 0.8), t, cv2.LINE_8)
            cv2.line(img, (x, y), (x, y + dy * L), _bgra(WHITE, 0.8), t, cv2.LINE_8)


def clock_text(t: float) -> str:
    """Video time as HH:MM:SS for the on-screen clock."""
    s = int(max(0, t))
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def blend(frame_bgr: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """CPU composite of the straight-alpha BGRA layer onto a BGR frame (stills, tests),
    the same maths qtivcomposer does on the GPU."""
    a = layer[:, :, 3:4].astype(np.float32) / 255.0
    out = frame_bgr.astype(np.float32) * (1.0 - a) + layer[:, :, :3].astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)
