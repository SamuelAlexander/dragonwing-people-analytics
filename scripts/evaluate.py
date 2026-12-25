#!/usr/bin/env python3
"""Compare the app's counts with hand counts, per scene.

Hand counts live in test-data/<scene>/handcount.csv, one row per check:

    kind,t,target,hand_min,hand_max
    zone,10.0,queue,5,7        # people in zone "queue" at t = 10.0 s: 5 clearly inside,
                               # 2 more standing on its edge
    line_in,,door,4,4          # people who crossed line "door" inwards over the clip
    line_out,,door,3,3
    line_in,30-50,door,3,5     # the same, counted only from 30 s to 50 s

A person counts when their feet (where they stand) are inside the zone. People whose
feet are on the edge, or hidden so that one can't tell, widen the range instead of
being guessed. A check passes when the app's number is inside the range, give or take
one person for zones; lines must be exact.

They were counted by eye on frames that show the zone or line but no detections
(`--sheet` renders those), so the count is not steered by the model's boxes.
The app's numbers come from replaying the board's raw track log
(results/<scene>/tracks.jsonl) through scene.py, the same code the board runs.

    python3 scripts/evaluate.py queue              # writes results/queue/eval.csv
    python3 scripts/evaluate.py --check            # every scene must reproduce its eval.csv
    python3 scripts/evaluate.py queue --sheet 5    # frames every 5 s, for hand counting
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from replay import load_frames  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402

ZONE_TOL = 1      # zone counts: within one person


def evaluate(scene: str) -> tuple[list[dict], bool]:
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{scene}.yaml"))
    hand = list(csv.DictReader(open(os.path.join(ROOT, "test-data", scene, "handcount.csv"))))
    zone_checks = sorted((float(r["t"]), r) for r in hand if r["kind"] == "zone")
    m = PeopleMonitor(cfg)
    rows = []
    pending = list(zone_checks)
    crossings = []                                  # (t, line, direction)
    for t, frame in load_frames(os.path.join(ROOT, "results", scene, "tracks.jsonl")):
        for e in m.update(t, frame):
            if e["event"] == "line_cross":
                crossings.append((t, e["line"], e["direction"]))
        while pending and t >= pending[0][0]:
            tc, r = pending.pop(0)
            zs = next(z for z in m.zones if z.rule.name == r["target"])
            rows.append({"kind": "zone", "t": f"{tc:.1f}", "target": r["target"],
                         "hand_min": int(r["hand_min"]), "hand_max": int(r["hand_max"]),
                         "app": zs.count})
    for r in hand:
        if r["kind"] in ("line_in", "line_out"):
            d = "in" if r["kind"] == "line_in" else "out"
            if r["t"]:                              # a window, "start-end" in seconds
                t0, t1 = (float(x) for x in r["t"].split("-"))
                app = sum(t0 <= tc < t1 and ln == r["target"] and dd == d
                          for tc, ln, dd in crossings)
            else:
                ls = next(x for x in m.lines if x.rule.name == r["target"])
                app = ls.line.counts[d]
            rows.append({"kind": r["kind"], "t": r["t"], "target": r["target"],
                         "hand_min": int(r["hand_min"]), "hand_max": int(r["hand_max"]),
                         "app": app})
    ok = True
    for r in rows:
        tol = ZONE_TOL if r["kind"] == "zone" else 0
        r["pass"] = r["hand_min"] - tol <= r["app"] <= r["hand_max"] + tol
        ok &= r["pass"]
    return rows, ok


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, ["kind", "t", "target", "hand_min", "hand_max", "app", "pass"],
                       lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def sheet(scene: str, every: float, crop=None, start: float = 0.0, end: float | None = None,
          per_sheet: int = 12) -> None:
    """Frames with the scene's geometry drawn (no detections), for counting by eye.
    With --crop x0,y0,x1,y1 (frame fractions) the frames are cut to that region and
    tiled, `per_sheet` to an image, so a walk across a line can be followed step by step."""
    import cv2
    import numpy as np
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{scene}.yaml"))
    cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", scene, "clip.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n / fps if end is None else end
    out = os.path.join(ROOT, "results", scene, "handcount")
    os.makedirs(out, exist_ok=True)
    tiles, k = [], 0
    t = start if crop else max(start, every)
    while t < end and t * fps < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        for z in cfg.zones:
            pts = np.array([(int(x * w), int(y * h)) for x, y in z.polygon], np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 255), 3)
        for ln in cfg.lines:
            cv2.line(img, (int(ln.a[0] * w), int(ln.a[1] * h)),
                     (int(ln.b[0] * w), int(ln.b[1] * h)), (0, 255, 255), 3)
        if crop:
            x0, y0, x1, y1 = crop
            img = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            tw = 640 if crop[2] - crop[0] < 0.7 else 960
            img = cv2.resize(img, (tw, int(tw * img.shape[0] / img.shape[1])))
        cv2.putText(img, f"t={t:.1f}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        if not crop:
            cv2.imwrite(os.path.join(out, f"t{t:05.1f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        else:
            tiles.append(img)
            if len(tiles) == per_sheet:
                _write_tiles(out, k, tiles)
                tiles, k = [], k + 1
        t = round(t + every, 3)
    if tiles:
        _write_tiles(out, k, tiles)
    print("frames in", out)


def _write_tiles(out: str, k: int, tiles: list) -> None:
    import cv2
    import numpy as np
    cols = 3 if tiles[0].shape[1] <= 640 else 2
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(os.path.join(out, f"sheet_{k:02d}.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?")
    ap.add_argument("--check", action="store_true",
                    help="every scene with an eval.csv must reproduce it")
    ap.add_argument("--sheet", type=float, metavar="SECONDS",
                    help="render frames every SECONDS for hand counting")
    ap.add_argument("--crop", help="with --sheet: x0,y0,x1,y1 region, tiled 12 to a sheet")
    ap.add_argument("--start", type=float, default=0.0, help="with --sheet: from (s)")
    ap.add_argument("--end", type=float, default=None, help="with --sheet: to (s)")
    a = ap.parse_args()
    if a.sheet:
        crop = [float(v) for v in a.crop.split(",")] if a.crop else None
        sheet(a.scene, a.sheet, crop, a.start, a.end)
        return
    if a.check:
        bad = []
        for path in sorted(glob.glob(os.path.join(ROOT, "results", "*", "eval.csv"))):
            scene = os.path.basename(os.path.dirname(path))
            if not os.path.exists(os.path.join(ROOT, "test-data", scene, "handcount.csv")):
                continue                       # scored against ground truth: mot_eval.py
            rows, _ = evaluate(scene)
            if to_csv(rows) != open(path).read():
                bad.append(scene)
            else:
                print(f"ok results/{scene}/eval.csv reproduces")
        if bad:
            sys.exit(f"no longer reproduce: {', '.join(bad)}")
        return
    rows, ok = evaluate(a.scene)
    text = to_csv(rows)
    with open(os.path.join(ROOT, "results", a.scene, "eval.csv"), "w") as f:
        f.write(text)
    print(text, end="")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
