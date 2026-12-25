#!/usr/bin/env python3
"""Is a clip real time? Walking pace from a track log, in body heights per second.

People walk at about 1.2 to 1.5 m/s and are about 1.7 m tall, so a walker in a real-time
clip covers roughly 0.6 to 0.9 of their own height per second. A time-lapse or sped-up
clip shows two or more. Looks at confident, reasonably large person tracks, measures each
one's foot movement over one-second windows, drops windows where the box height changes by
more than a quarter (a track ID passing to another person), and reports the median of the
windows where someone is moving (over 0.2 heights/s), so people standing still don't count.

    python3 scripts/pace.py results/queue/tracks.jsonl [--aspect 1.778]
"""
import argparse
import json
import math
from collections import defaultdict


def pace(path: str, aspect: float = 16 / 9) -> tuple[float, int]:
    tracks = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        t = (r["pts"] if r["pts"] is not None else r["ts"]) / 1e9
        for tid, lab, conf, x, y, w, h in r["boxes"]:
            if lab == "person" and conf >= 50 and h >= 0.15:
                tracks[tid].append((t, x + w / 2, y + h, h))
    speeds = []
    for pts in tracks.values():
        j = 0
        for i in range(len(pts)):
            while j < len(pts) and pts[j][0] - pts[i][0] < 1.0:
                j += 1
            if j >= len(pts):
                break
            (t0, x0, y0, h0), (t1, x1, y1, h1) = pts[i], pts[j]
            if abs(h1 - h0) / h0 > 0.25:
                continue
            d = math.hypot((x1 - x0) * aspect, y1 - y0)
            v = d / ((h0 + h1) / 2) / (t1 - t0)
            if v > 0.2:
                speeds.append(v)
    speeds.sort()
    return (speeds[len(speeds) // 2] if speeds else 0.0), len(speeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--aspect", type=float, default=16 / 9)
    a = ap.parse_args()
    for p in a.logs:
        v, n = pace(p, a.aspect)
        print(f"{p}: walkers' pace {v:.2f} body heights/s ({n} samples)")
