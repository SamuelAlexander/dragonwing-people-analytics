"""Scenario tests for the scene engine on synthetic tracks (no board needed).

    python3 scripts/tests/test_scene.py      (or: python3 -m pytest scripts/tests -q)
"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from imsdk_meta import Box, Frame  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402

FPS = 30


def person(tid, cx, foot_y, h=0.3):
    """A person box whose foot point is (cx, foot_y)."""
    return Box("person", 90, cx - 0.04, foot_y - h, 0.08, h, track_id=tid)


def lerp(a, b, t0, t1, t):
    if t <= t0:
        return a
    if t >= t1:
        return b
    return a + (b - a) * (t - t0) / (t1 - t0)


def run(cfg, script, seconds):
    m = PeopleMonitor(SceneConfig.from_dict(cfg))
    events = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        events += m.update(t, Frame(int(t * 1e9), script(t)))
    return events, m


def kinds(events, kind):
    return [e for e in events if e["event"] == kind]


DOOR = {"name": "door", "title": "Door",
        "lines": [{"name": "door", "a": [0.2, 0.5], "b": [0.8, 0.5], "in_dir": "down",
                   "occupancy": True, "tailgate_s": 1.5}]}


def test_door_counts_in_and_out():
    def script(t):
        boxes = []
        if t < 4:                                     # 1 walks down: in
            boxes.append(person(1, 0.5, lerp(0.3, 0.7, 0, 4, t)))
        if 5 < t < 9:                                 # 2 walks up: out
            boxes.append(person(2, 0.4, lerp(0.8, 0.2, 5, 9, t)))
        return boxes
    events, m = run(DOOR, script, 10)
    crosses = [(e["track"], e["direction"]) for e in kinds(events, "line_cross")]
    assert crosses == [(1, "in"), (2, "out")], crosses
    assert m.status()["lines"]["door"] == {"in": 1, "out": 1, "inside": 0}


def test_wobble_on_the_line_counts_once():
    """A box whose foot point jitters across the line by less than the margin, then
    finishes the walk, is one crossing, not one per wobble."""
    def script(t):
        y = lerp(0.3, 0.5, 0, 2, t) if t < 2 else \
            (0.5 + 0.012 * (1 if int(t * 10) % 2 else -1) if t < 5 else lerp(0.5, 0.7, 5, 6, t))
        return [person(1, 0.5, y)]
    events, _ = run(DOOR, script, 7)
    assert len(kinds(events, "line_cross")) == 1


def test_crossing_beyond_the_segment_does_not_count():
    events, _ = run(DOOR, lambda t: [person(1, 0.95, lerp(0.3, 0.7, 0, 3, t))], 4)
    assert not kinds(events, "line_cross")


def test_id_swap_jump_is_not_a_crossing():
    """Track 1 stands above the line; its ID jumps to someone below it (a tracker
    swap). That must not count as walking through the door."""
    def script(t):
        return [person(1, 0.5, 0.3 if t < 2 else 0.75)]
    events, _ = run(DOOR, script, 4)
    assert not kinds(events, "line_cross")


def test_id_swap_to_nearer_person_is_not_a_crossing():
    """Track 1 stands just above the line, far away (short box). Its ID passes to a
    person close to the camera (tall box) walking just below the line: the feet barely
    move, the box size jumps. Not a crossing."""
    def script(t):
        if t < 2:
            return [person(1, 0.5, 0.47, h=0.2)]
        return [person(1, 0.5 + 0.02 * (t - 2), 0.53, h=0.5)]
    events, _ = run(DOOR, script, 4)
    assert not kinds(events, "line_cross")


def test_legs_appearing_across_the_line_still_count():
    """A follower walks behind someone, feet hidden: its box ends at the leader's back.
    When the leader moves aside the legs appear and the box bottom jumps across the
    line in one frame, but the head stays put. Same person, so it counts (synthetic
    gate clip, 2026-12-09: the old guard dropped this crossing)."""
    def script(t):
        top = lerp(0.18, 0.21, 0, 3, t)                # walking slowly down the frame
        bottom = top + (0.27 if t < 1.5 else 0.33)     # feet appear at t = 1.5 s
        return [Box("person", 90, 0.46, top, 0.08, bottom - top, track_id=1)]
    events, _ = run(DOOR, script, 4)
    assert [e["direction"] for e in kinds(events, "line_cross")] == ["in"], events


def test_one_frame_bounce_back_counts_once():
    """A box bottom that bounces back across the line for one frame, further than the
    margin (synthetic gate clip, RTMDet, 2026-12-09: in, out, in within 0.07 s)."""
    def script(t):
        y = lerp(0.40, 0.60, 0, 2, t)
        top = y - 0.3
        if abs(t - 1.5) < 0.5 / FPS:
            y = 0.475                                  # the bottom alone, one frame back
        return [Box("person", 90, 0.46, top, 0.08, y - top, track_id=1)]
    events, _ = run(DOOR, script, 3)
    assert [e["direction"] for e in kinds(events, "line_cross")] == ["in"], events


def test_tailgate():
    def script(t):
        return [person(1, 0.48, lerp(0.3, 0.7, 0, 2, t)),
                person(2, 0.52, lerp(0.3, 0.7, 0.8, 2.8, t)),     # same lane, 0.8 s behind
                person(3, 0.5, lerp(0.3, 0.7, 6, 8, t))]           # alone: fine
    events, _ = run(DOOR, script, 9)
    tg = kinds(events, "tailgate")
    assert len(tg) == 1 and tg[0]["tracks"] == [1, 2] and 0.7 < tg[0]["gap_s"] < 0.9, tg
    _, m = run(DOOR, script, 2.5)                              # while the alert is on screen
    ln = m.scene()["lines"][0]
    assert ln["flash"] and ln["note"] == "Two through together", ln


def test_side_by_side_is_not_tailgating():
    """Two people through two different gates at the same moment."""
    def script(t):
        return [person(1, 0.25, lerp(0.3, 0.7, 0, 2, t)),
                person(2, 0.75, lerp(0.3, 0.7, 0.1, 2.1, t))]
    events, _ = run(DOOR, script, 3)
    assert len(kinds(events, "line_cross")) == 2 and not kinds(events, "tailgate")


def test_tailgate_one_lane_line():
    """A line across a single door: the follower half a step to the side still counts."""
    door = {**DOOR, "lines": [{**DOOR["lines"][0], "tailgate_lane": 1.0}]}
    def script(t):
        return [person(1, 0.35, lerp(0.3, 0.7, 0, 2, t)),
                person(2, 0.65, lerp(0.3, 0.7, 0.5, 2.5, t))]
    assert not kinds(run(DOOR, script, 3)[0], "tailgate")     # the default lane: missed
    assert len(kinds(run(door, script, 3)[0], "tailgate")) == 1


QUEUE = {"name": "queue", "title": "Queue",
         "zones": [{"name": "queue", "polygon": [[0, 0.4], [1, 0.4], [1, 1], [0, 1]],
                    "wait": True, "min_stay_s": 2, "dwell_limit_s": 6, "capacity": 2}]}


def test_queue_count_wait_and_limits():
    # three people queue for 4, 8 and 12 s, a passer-by crosses for 1 s
    def script(t):
        b = []
        for tid, t0, t1 in ((1, 1, 5), (2, 1, 9), (3, 1, 13)):
            if t0 <= t < t1:
                b.append(person(tid, 0.2 * tid, 0.8))
        if 3 <= t < 4:
            b.append(person(9, 0.9, 0.7))
        return b
    events, m = run(QUEUE, script, 16)
    exits = {e["track"]: e["stay_s"] for e in kinds(events, "zone_exit")}
    assert set(exits) == {1, 2, 3, 9}
    assert abs(exits[1] - 4) < 0.1 and abs(exits[3] - 12) < 0.1
    zs = m.zones[0]
    assert [round(s, 1) for s in zs.stays] == [exits[1], exits[2], exits[3]]   # the passer-by is left out
    assert abs(zs.wait_s - 8) < 0.1
    assert {e["track"] for e in kinds(events, "dwell_over")} == {2, 3}
    over = [e["event"] for e in events if e["event"] in ("over_capacity", "capacity_ok")]
    assert over == ["over_capacity", "capacity_ok"], over


def test_dropout_within_grace_is_one_stay():
    def script(t):
        return [] if 2 <= t < 2.8 else [person(1, 0.5, 0.8)] if t < 5 else []
    events, _ = run(QUEUE, script, 8)
    assert len(kinds(events, "zone_enter")) == 1
    assert len(kinds(events, "zone_exit")) == 1


def test_no_dwell_alert_after_leaving_just_under_the_limit():
    # stays 5.8 s against a 6 s limit, then leaves; the grace period must not carry the
    # timer past the limit (the alert and the logged stay would disagree)
    def script(t):
        return [person(1, 0.5, 0.8)] if 1 <= t < 6.8 else []
    events, _ = run(QUEUE, script, 10)
    assert kinds(events, "dwell_over") == []
    assert abs(kinds(events, "zone_exit")[0]["stay_s"] - 5.8) < 0.1


def test_count_ignores_single_frame_ghost():
    def script(t):
        b = [person(1, 0.3, 0.8)]
        if abs(t - 2.0) < 0.01:
            b.append(person(5, 0.6, 0.8))
        return b
    m = PeopleMonitor(SceneConfig.from_dict(QUEUE))
    seen = set()
    for i in range(4 * FPS):
        t = i / FPS
        m.update(t, Frame(int(t * 1e9), script(t)))
        seen.add(m.zones[0].count)
    assert seen == {1}, seen


def test_fitting_room_scene():
    """The fitting-room YAML on a synthetic corridor: five people go in through the
    entrance (one more than the four booths), two come out; one person waits in the
    corridor past the limit."""
    cfg = SceneConfig.load(os.path.join(HERE, "..", "..", "configs", "fitting-room.yaml"))
    cfg.zones[0].dwell_limit_s = 6
    m = PeopleMonitor(cfg)
    events = []

    def walk(tid, t0, up=True):
        def y(t):
            return lerp(0.85, 0.6, t0, t0 + 1.5, t) if up else lerp(0.6, 0.85, t0, t0 + 1.5, t)
        return tid, t0, y

    walkers = [walk(i, 1 + 2 * i) for i in range(1, 6)] + [walk(20, 14, False), walk(21, 17, False)]
    for i in range(int(22 * FPS)):
        t = i / FPS
        boxes = [person(tid, 0.65, y(t)) for tid, t0, y in walkers if t0 - 0.5 <= t <= t0 + 2]
        if 2 <= t < 12:
            boxes.append(person(30, 0.3, 0.9))              # waiting in the corridor
        events += m.update(t, Frame(int(t * 1e9), boxes))
    st = m.status()
    assert st["lines"]["entrance"] == {"in": 5, "out": 2, "inside": 3}, st
    assert [e["event"] for e in events if "capacity" in e["event"]] == ["over_capacity", "capacity_ok"]
    assert [e["track"] for e in kinds(events, "dwell_over")] == [30]


def test_every_config_loads():
    cfgs = sorted(glob.glob(os.path.join(HERE, "..", "..", "configs", "*.yaml")))
    for path in cfgs:
        cfg = SceneConfig.load(path)
        assert cfg.zones or cfg.lines, path
        assert not cfg.edge_problems(), (path, cfg.edge_problems())


def test_zone_at_frame_bottom_is_flagged():
    cfg = SceneConfig.from_dict({"name": "z", "title": "Z", "zones": [
        {"name": "z", "polygon": [[0, 0.6], [1, 0.6], [1, 1.0], [0, 1.0]]}]})
    assert cfg.edge_problems()
    for bottom in (0.95, 1.05):   # above the band or past it: both fine
        ok = SceneConfig.from_dict({"name": "z", "title": "Z", "zones": [
            {"name": "z", "polygon": [[0, 0.6], [1, 0.6], [1, bottom], [0, bottom]]}]})
        assert not ok.edge_problems(), bottom


def test_cut_boxes_score_alike():
    # a person cut by the frame bottom: truth box ends at exactly 1.0, the detector's at
    # 0.985; after cut_alike both are on the same side of any zone edge
    from analytics import Zone
    from mot_eval import cut_alike
    truth = cut_alike(Box("person", 100, 0.45, 0.7, 0.1, 0.3, track_id=1))
    app = cut_alike(Box("person", 90, 0.45, 0.705, 0.1, 0.28, track_id=1))
    for bottom in (1.0, 0.95, 1.05):
        z = Zone("z", [(0, 0.6), (1, 0.6), (1, bottom), (0, bottom)])
        assert z.contains(truth) == z.contains(app), bottom


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"ok {n} scene tests")
