"""Reusable video-analytics primitives on top of tracked boxes.

Nothing here knows about any one scene. Every people-analytics scene (queue, waiting
room, door, cash desk, gate, fitting-room corridor) is built from the same few parts:
zones with per-track dwell, dwell timers with a grace period, line crossings, and
per-track history.

All times are video time in seconds (from buffer timestamps), so a file processed at
170 FPS behaves exactly like the same scene live at 30 FPS. All coordinates are
normalized to the frame (0-1), as IMSDK delivers them; pass `aspect` (width/height)
wherever a real distance matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from imsdk_meta import Box


# --------------------------------------------------------------------------- geometry
def foot(b: Box) -> tuple[float, float]:
    """Bottom-center: where a person stands or a bag rests."""
    return b.cx, b.bottom


def dist(p: tuple[float, float], q: tuple[float, float], aspect: float = 16 / 9) -> float:
    """Distance in frame-height units (x is scaled by the aspect ratio)."""
    return math.hypot((p[0] - q[0]) * aspect, p[1] - q[1])


def point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


# --------------------------------------------------------------------------- timers
class DwellTimer:
    """Time a condition has held, tolerating short dropouts.

    `update(t, cond)` each frame. The timer starts the first time `cond` is true and
    keeps running through gaps shorter than `grace_s` (a missed detection, someone
    briefly blocking the view); a gap longer than that resets it.
    """

    def __init__(self, grace_s: float = 1.0):
        self.grace_s = grace_s
        self.start: float | None = None
        self.last_true: float | None = None

    def update(self, t: float, cond: bool) -> float:
        if cond:
            if self.start is None or (self.last_true is not None
                                      and t - self.last_true > self.grace_s):
                self.start = t
            self.last_true = t
        elif self.last_true is not None and t - self.last_true > self.grace_s:
            self.start = None
            self.last_true = None
        return self.elapsed(t)

    def elapsed(self, t: float) -> float:
        return t - self.start if self.start is not None else 0.0

    def reset(self) -> None:
        self.start = self.last_true = None


# --------------------------------------------------------------------------- zones
@dataclass
class Zone:
    """Polygon region with per-track dwell times (occupancy, queue, waiting area).

    A track is inside when its foot point (bottom-center of the box) is in the polygon.
    Its timer survives dropouts shorter than `grace_s` (a missed detection, someone
    walking past in front); after a longer gap the stay is over. `update()` returns the
    tracks inside now; `entered` and `exited` hold this frame's changes, each exit with
    the length of the stay that just ended.
    """

    name: str
    polygon: list[tuple[float, float]]
    grace_s: float = 1.0
    timers: dict[int, DwellTimer] = field(default_factory=dict)
    entered: list[int] = field(default_factory=list)
    exited: list[tuple[int, float]] = field(default_factory=list)

    def contains(self, b: Box) -> bool:
        return point_in_polygon(foot(b), self.polygon)

    def update(self, t: float, boxes: list[Box]) -> dict[int, float]:
        """Returns {track_id: seconds inside} for tracks currently inside."""
        self.entered, self.exited = [], []
        inside = {b.track_id for b in boxes if b.track_id is not None and self.contains(b)}
        for tid in inside:
            self.timers.setdefault(tid, DwellTimer(self.grace_s))
        seen = {}
        for tid in list(self.timers):
            timer = self.timers[tid]
            start, last = timer.start, timer.last_true
            d = timer.update(t, tid in inside)
            if start is not None and (timer.start is None or timer.start != start):
                self.exited.append((tid, last - start))    # the stay ended (or restarted)
            if timer.start is not None and timer.start != start:
                self.entered.append(tid)
            if timer.start is None:
                del self.timers[tid]
            elif tid in inside:
                seen[tid] = d
        return seen

    def stays(self, t: float) -> dict[int, float]:
        """Every stay still running, including tracks inside their grace period, timed
        to the last frame each track was seen inside: a track that has just left does
        not keep ageing through the grace period, so a limit fires only on time the
        person was actually there, and agrees with the stay logged when they leave."""
        return {tid: tm.last_true - tm.start for tid, tm in self.timers.items()
                if tm.start is not None and tm.last_true is not None}


# --------------------------------------------------------------------------- lines
@dataclass
class Line:
    """Tripwire between `a` and `b`: counts tracks whose foot point crosses it.

    `in_dir` is the direction of travel that counts as "in", as an image-space vector
    (x right, y down): (0, 1) means walking down the frame. Three guards keep jittery
    boxes and tracker mistakes from counting:
      - hysteresis: a track's side changes only once its foot point is more than
        `margin` (frame heights) from the line, so a box wobbling on the line counts
        once, not on every wobble;
      - hold: the new side must last `hold_s` before the crossing counts, so a box
        whose bottom bounces back across for a frame (a detector flicker wider than
        the margin) counts once;
      - the segment: the crossing must happen between `a` and `b` (plus 5 %), not on
        the line's extension;
      - plausibility: a track ID can pass from one person to another. When both the
        foot point and the head point (top-center) jump faster than `max_speed` frame
        heights per second, or the box height changes by more than `max_resize` within
        a second while both points move more than `margin`, that is a swap, not a
        walk: the track's side is forgotten instead of counted. One edge moving alone
        is the same person coming out from behind someone (legs appearing below a
        person in front), which must still count.
    """

    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    in_dir: tuple[float, float] = (0.0, 1.0)
    margin: float = 0.02
    max_speed: float = 1.5
    max_resize: float = 0.3
    hold_s: float = 0.1
    aspect: float = 16 / 9
    counts: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    _side: dict[int, int] = field(default_factory=dict)
    _pending: dict[int, tuple[int, float]] = field(default_factory=dict)
    _last: dict[int, tuple[float, tuple[float, float], float, tuple[float, float]]] = \
        field(default_factory=dict)

    def _vec(self, p):
        return ((p[0] - self.a[0]) * self.aspect, p[1] - self.a[1])

    def _geom(self, p: tuple[float, float]) -> tuple[float, float]:
        """(signed distance in frame heights, position along a->b in 0..1)."""
        dx, dy = self._vec(self.b)
        px, py = self._vec(p)
        length = math.hypot(dx, dy) or 1e-9
        return (dx * py - dy * px) / length, (px * dx + py * dy) / (length * length)

    @property
    def in_sign(self) -> int:
        dx, dy = self._vec(self.b)
        return 1 if dx * self.in_dir[1] - dy * self.in_dir[0] * self.aspect > 0 else -1

    def update(self, t: float, boxes: list[Box]) -> list[tuple[int, str, float]]:
        """Crossings this frame: (track, "in" or "out", where along a->b, 0..1)."""
        crossed = []
        for b in boxes:
            tid = b.track_id
            if tid is None:
                continue
            p = foot(b)
            head = (b.cx, b.y)
            last = self._last.get(tid)
            self._last[tid] = (t, p, b.h, head)
            if last is not None:
                dt = max(t - last[0], 1 / 30)
                moved = min(dist(p, last[1], self.aspect), dist(head, last[3], self.aspect))
                resized = abs(b.h - last[2]) / max(last[2], 1e-6) > self.max_resize
                if moved / dt > self.max_speed or \
                        (resized and dt < 1.0 and moved > self.margin):
                    self._side.pop(tid, None)        # an ID swap, not a walk
                    self._pending.pop(tid, None)
                    continue
            d, along = self._geom(p)
            if abs(d) < self.margin:
                continue                             # on the line: wait to see where it goes
            side = 1 if d > 0 else -1
            prev = self._side.get(tid)
            if prev is None or prev == side:
                self._side[tid] = side
                self._pending.pop(tid, None)
                continue
            pend = self._pending.get(tid)
            if pend is None or pend[0] != side:
                pend = self._pending[tid] = (side, t)
            if t - pend[1] < self.hold_s - 1e-6:
                continue                             # crossed: wait for it to hold
            if -0.05 <= along <= 1.05:
                direction = "in" if side == self.in_sign else "out"
                self.counts[direction] += 1
                crossed.append((tid, direction, along))
            self._side[tid] = side
            self._pending.pop(tid, None)
        for tid in [k for k, v in self._last.items() if t - v[0] > 5.0]:
            self._last.pop(tid, None)
            self._side.pop(tid, None)
            self._pending.pop(tid, None)
        return crossed
