"""One people-analytics engine, configured per scene by a small YAML file.

A scene is a camera view plus its geometry and thresholds: zones (queue, waiting area,
counter) and lines (door, gate, fitting-room entrance). The same code runs every
scene; only the YAML changes. See configs/*.yaml.

    cfg = SceneConfig.load("configs/queue.yaml")
    mon = PeopleMonitor(cfg)
    events = mon.update(t, frame)     # every frame: t in video seconds, tracked boxes
    mon.scene()                       # what the overlay draws
    mon.status()                      # the once-a-second summary (MQTT)

Counts lean on what survives tracker mistakes: zone occupancy is the number of people
standing in the zone in this frame, and line counts need a whole crossing. Per-person
dwell does use track IDs, so it is reported per stay and summarized with medians.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field

from analytics import Line, Zone
from imsdk_meta import Box, Frame

DIRS = {"down": (0.0, 1.0), "up": (0.0, -1.0), "right": (1.0, 0.0), "left": (-1.0, 0.0)}


# --------------------------------------------------------------------------- config
@dataclass
class ZoneRule:
    name: str
    polygon: list[tuple[float, float]]
    label: str = ""                    # on screen; defaults to the name
    grace_s: float = 1.5               # a stay survives dropouts this long
    dwell_limit_s: float | None = None # event when one stay passes this
    capacity: int | None = None        # event when the count goes above this
    wait: bool = False                 # queue: estimate the wait from finished stays
    wait_last: int = 5                 # ...the median of this many most recent
    min_stay_s: float = 3.0            # stays shorter than this are passers-by


@dataclass
class LineRule:
    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    label: str = ""
    in_dir: str = "down"               # direction of travel that counts as "in"
    margin: float = 0.02               # hysteresis band, frame heights
    hold_s: float = 0.1                # the new side must last this long to count
    occupancy: bool = False            # show ins minus outs (people inside)
    occupancy_label: str = "Inside"
    tailgate_s: float | None = None    # two "in" crossings closer than this: event...
                                       # (timed when each crossing is confirmed, past margin and
                                       # hold_s, so the gap is an estimate: a foot planted just
                                       # past the line confirms late)
    tailgate_lane: float = 0.15        # ...and this close along the line (share of its length);
                                       # 1.0 for a line across one door or lane
    capacity: int | None = None        # event when ins minus outs goes above this


# The band round the frame bottom where boxes of people cut off by the frame end (truth
# at exactly 1.0, the detector's 0.98 to 1.03). A zone edge there splits them at random, so
# a zone stops above it (people with their feet in view) or runs past it (everyone down to
# the frame edge, cut off or not).
EDGE_BAND = (0.97, 1.03)


@dataclass
class SceneConfig:
    name: str
    title: str
    camera: str = "CAM 01"
    classes: tuple[str, ...] = ("person",)
    confidence: float = 30.0           # detector threshold, percent
    min_height: float = 0.0            # ignore boxes shorter than this (frame heights)
    smooth_s: float = 0.5              # zone counts: median over this window
    aspect: float = 16 / 9
    zones: list[ZoneRule] = field(default_factory=list)
    lines: list[LineRule] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "SceneConfig":
        d = dict(d)
        zones = [ZoneRule(**{**z, "polygon": [tuple(p) for p in z["polygon"]]})
                 for z in d.pop("zones", []) or []]
        lines = [LineRule(**{**ln, "a": tuple(ln["a"]), "b": tuple(ln["b"])})
                 for ln in d.pop("lines", []) or []]
        for ln in lines:
            if ln.in_dir not in DIRS:
                raise ValueError(f"line {ln.name}: in_dir must be one of {sorted(DIRS)}")
        if "classes" in d:
            d["classes"] = tuple(d["classes"])
        return cls(**d, zones=zones, lines=lines)

    def edge_problems(self) -> list[str]:
        """Zones that reach into the band the frame bottom cuts people off in. A box cut by
        the frame ends at the frame edge, not at the feet, so it has no foot point: a zone
        there counts whoever is cut off, and a scorer's truth boxes (ending at exactly 1.0)
        and the detector's (0.98 to 0.999) land on different sides of an edge at 1.0."""
        lo, hi = EDGE_BAND
        return [f"zone {z.name}: an edge at y {y:.2f}, on the frame bottom; stop the zone at "
                f"{lo} or above, or run it past {hi}" for z in self.zones
                for y in sorted({y for _, y in z.polygon}) if lo < y < hi]

    @classmethod
    def load(cls, path: str) -> "SceneConfig":
        import yaml
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))


# --------------------------------------------------------------------------- monitor
def _mss(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


class _ZoneState:
    def __init__(self, rule: ZoneRule, grace_s: float):
        self.rule = rule
        self.zone = Zone(rule.name, rule.polygon, grace_s)
        self.counts: deque[tuple[float, int]] = deque()
        self.count = 0
        self.stays: deque[float] = deque(maxlen=max(1, rule.wait_last))
        self.flagged: set[int] = set()           # tracks past the dwell limit
        self.over = False                        # above capacity
        self.inside: dict[int, float] = {}

    @property
    def wait_s(self) -> float | None:
        return statistics.median(self.stays) if len(self.stays) >= 2 else None


class _LineState:
    def __init__(self, rule: LineRule, aspect: float):
        self.rule = rule
        self.line = Line(rule.name, rule.a, rule.b, DIRS[rule.in_dir], rule.margin,
                         aspect=aspect,
                         hold_s=rule.hold_s)
        self.last_in: tuple[float, int, float] | None = None   # t, track, along
        self.flash_until = -1.0                  # overlay highlight after an event
        self.note = ""                           # what the overlay says meanwhile
        self.over = False

    @property
    def inside(self) -> int:
        return self.line.counts["in"] - self.line.counts["out"]


class PeopleMonitor:
    def __init__(self, cfg: SceneConfig):
        self.cfg = cfg
        self.zones = [_ZoneState(z, z.grace_s) for z in cfg.zones]
        self.lines = [_LineState(ln, cfg.aspect) for ln in cfg.lines]
        self.t = 0.0
        self.people: list[Box] = []

    def set_aspect(self, aspect: float) -> None:
        self.cfg.aspect = aspect
        for ls in self.lines:
            ls.line.aspect = aspect

    def _keep(self, b: Box) -> bool:
        return b.label in self.cfg.classes and b.track_id is not None \
            and b.h >= self.cfg.min_height

    def update(self, t: float, frame: Frame) -> list[dict]:
        self.t = t
        self.people = [b for b in frame.boxes if self._keep(b)]
        events: list[dict] = []

        def ev(kind: str, **kw) -> None:
            events.append({"event": kind, "scene": self.cfg.name, "t": round(t, 2), **kw})

        for zs in self.zones:
            r = zs.rule
            zs.inside = zs.zone.update(t, self.people)
            for tid in zs.zone.entered:
                ev("zone_enter", zone=r.name, track=tid)
            for tid, stay in zs.zone.exited:
                ev("zone_exit", zone=r.name, track=tid, stay_s=round(stay, 1))
                if stay >= r.min_stay_s:
                    zs.stays.append(stay)
                zs.flagged.discard(tid)
            # Smoothed head count: the median over a short window ignores one-frame
            # misses and one-frame ghost boxes.
            zs.counts.append((t, len(zs.inside)))
            while zs.counts and t - zs.counts[0][0] > self.cfg.smooth_s:
                zs.counts.popleft()
            zs.count = int(statistics.median_low(sorted(c for _, c in zs.counts)))
            if r.dwell_limit_s is not None:
                for tid, d in zs.zone.stays(t).items():
                    if d >= r.dwell_limit_s and tid not in zs.flagged:
                        zs.flagged.add(tid)
                        ev("dwell_over", zone=r.name, track=tid, limit_s=r.dwell_limit_s,
                           stay_s=round(d, 1))
            if r.capacity is not None:
                over = zs.count > r.capacity
                if over != zs.over:
                    zs.over = over
                    ev("over_capacity" if over else "capacity_ok", zone=r.name,
                       count=zs.count, capacity=r.capacity)

        for ls in self.lines:
            r = ls.rule
            for tid, direction, along in ls.line.update(t, self.people):
                ev("line_cross", line=r.name, track=tid, direction=direction,
                   ins=ls.line.counts["in"], outs=ls.line.counts["out"],
                   inside=max(0, ls.inside))
                if direction != "in":
                    continue
                # Two people through the same gate in one cycle: close in time, and close
                # along the line (side by side through two gates is not tailgating).
                if r.tailgate_s is not None and ls.last_in is not None \
                        and t - ls.last_in[0] <= r.tailgate_s and ls.last_in[1] != tid \
                        and abs(along - ls.last_in[2]) <= r.tailgate_lane:
                    ev("tailgate", line=r.name, tracks=[ls.last_in[1], tid],
                       gap_s=round(t - ls.last_in[0], 2))
                    ls.flash_until = t + 2.0
                    ls.note = "Two through together"
                ls.last_in = (t, tid, along)
            if r.capacity is not None:
                over = ls.inside > r.capacity
                if over != ls.over:
                    ls.over = over
                    ev("over_capacity" if over else "capacity_ok", line=r.name,
                       count=max(0, ls.inside), capacity=r.capacity)
        return events

    # ------------------------------------------------------------------- outputs
    def status(self) -> dict:
        """The scene's state now: once a second to MQTT, and the overlay's panel."""
        out = {"scene": self.cfg.name, "camera": self.cfg.camera, "t": round(self.t, 2),
               "people": len(self.people), "zones": {}, "lines": {}}
        for zs in self.zones:
            z = {"count": zs.count}
            if zs.rule.wait:
                z["wait_s"] = None if zs.wait_s is None else round(zs.wait_s, 1)
            if zs.rule.dwell_limit_s is not None:
                z["over_limit"] = len(zs.flagged)
            out["zones"][zs.rule.name] = z
        for ls in self.lines:
            c = ls.line.counts
            out["lines"][ls.rule.name] = {"in": c["in"], "out": c["out"],
                                          "inside": max(0, ls.inside)}
        return out

    def scene(self) -> dict:
        """What the overlay draws for the frame just processed (hud.py)."""
        t = self.t
        where: dict[int, tuple[str, float, bool]] = {}   # track -> (zone, stay, over limit)
        zones = []
        for zs in self.zones:
            r = zs.rule
            for tid, d in zs.inside.items():
                over = r.dwell_limit_s is not None and d >= r.dwell_limit_s
                where.setdefault(tid, (r.name, d, over))
            metrics = [(r.label or r.name.capitalize(), str(zs.count))]
            if r.wait:
                metrics.append(("Est. wait", "-" if zs.wait_s is None else _mss(zs.wait_s)))
            if r.dwell_limit_s is not None:
                metrics.append((f"Over {_mss(r.dwell_limit_s)}", str(len(zs.flagged))))
            if r.capacity is not None:
                metrics.append(("Capacity", str(r.capacity)))
            zones.append({"name": r.name, "label": r.label or r.name.capitalize(),
                          "polygon": r.polygon, "count": zs.count, "over": zs.over,
                          "limit": r.dwell_limit_s, "metrics": metrics})
        lines = []
        for ls in self.lines:
            r = ls.rule
            c = ls.line.counts
            metrics = [("In", str(c["in"])), ("Out", str(c["out"]))]
            if r.occupancy:
                metrics.append((r.occupancy_label, str(max(0, ls.inside))))
            lines.append({"name": r.name, "label": r.label or r.name.capitalize(),
                          "a": r.a, "b": r.b, "in_dir": DIRS[r.in_dir],
                          "flash": t < ls.flash_until, "over": ls.over, "metrics": metrics,
                          "note": ls.note if t < ls.flash_until else ""})
        people = []
        for b in self.people:
            z = where.get(b.track_id)
            people.append({"id": b.track_id, "box": b,
                           "zone": z[0] if z else None, "stay": z[1] if z else 0.0,
                           "over": bool(z and z[2]),
                           "limit": next((zs.rule.dwell_limit_s for zs in self.zones
                                          if z and zs.rule.name == z[0]), None)})
        return {"t": t, "title": self.cfg.title, "people": people, "zones": zones,
                "lines": lines}
