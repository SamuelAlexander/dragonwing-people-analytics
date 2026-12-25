#!/usr/bin/env python3
"""Re-run a scene offline on a raw track log (people_app.py --log).

The board's pipeline stays the source of truth for detections and tracks; this lets
you try zones, lines and thresholds on any computer in a second, without re-running
the video. With --video and --still it also renders overlaid frames on the CPU (the
same layer the board composites on the GPU), for checking geometry by eye.

    python3 replay.py results/queue/tracks.jsonl --scene configs/queue.yaml
    python3 replay.py results/queue/tracks.jsonl --scene configs/queue.yaml \\
        --video test-data/queue.mp4 --still 12.5 --out results/queue/still.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from imsdk_meta import Box, Frame  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402


def load_frames(path: str):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            boxes = [Box(lab, conf, x, y, w, h, track_id=tid)
                     for tid, lab, conf, x, y, w, h in r["boxes"]]
            yield (r["pts"] if r["pts"] is not None else r["ts"]) / 1e9, Frame(r["ts"], boxes)


def replay(path: str, cfg: SceneConfig, on_frame=None) -> tuple[list[dict], PeopleMonitor]:
    m = PeopleMonitor(cfg)
    events = []
    for i, (t, frame) in enumerate(load_frames(path), 1):
        for e in m.update(t, frame):
            e["frame"] = i
            events.append(e)
        if on_frame:
            on_frame(i, t, m)
    return events, m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--video", help="the clip the log came from (for --still)")
    ap.add_argument("--still", type=float, action="append", default=[],
                    help="video time (s) to render; repeatable")
    ap.add_argument("--out", default="still.jpg", help="still path (index added if several)")
    ap.add_argument("--quiet", action="store_true", help="only the final status")
    ap.add_argument("--brand", action="store_true",
                    help="draw stills in the author's brand (needs his studio folder; brand_v4.py) "
                         "instead of hud.py's overlay")
    ap.add_argument("--size", help="scale stills to WxH, e.g. 1280x720")
    a = ap.parse_args()
    cfg = SceneConfig.load(a.scene)
    cfg.aspect = a.aspect

    wanted = sorted(a.still)
    renders = {}
    hud = None

    def on_frame(i, t, m):
        nonlocal hud
        while wanted and t >= wanted[0]:
            import cv2
            import hud as hudmod
            cap = cv2.VideoCapture(a.video)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i - 1)
            ok, img = cap.read()
            cap.release()
            if not ok:
                raise SystemExit(f"cannot read frame {i} of {a.video}")
            if a.brand:
                import brand_v4 as B
                pic = B.draw_scene(B.bgr_to_pil(img), m.scene(), cfg.camera, hudmod.clock_text(t))
                renders[wanted.pop(0)] = B.pil_to_bgr(pic)
                continue
            if hud is None:
                hud = hudmod.Hud(img.shape[1], img.shape[0], camera=cfg.camera)
            layer = hud.render(m.scene(), clock=hudmod.clock_text(t))
            renders[wanted.pop(0)] = hudmod.blend(img, layer)

    events, m = replay(a.log, cfg, on_frame if wanted and a.video else None)
    if not a.quiet:
        for e in events:
            print(json.dumps(e))
    print(json.dumps(m.status()))
    if renders:
        import cv2
        stem, ext = os.path.splitext(a.out)
        for k, (t, img) in enumerate(sorted(renders.items())):
            path = a.out if len(renders) == 1 else f"{stem}_{k}{ext}"
            import numpy as np
            from shapes import bug       # the corner mark (white or black, so BGR is fine)
            if a.size:
                img = cv2.resize(img, tuple(int(v) for v in a.size.split("x")), interpolation=cv2.INTER_AREA)
            cv2.imwrite(path, np.ascontiguousarray(bug(img, "")), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print("wrote", path, f"t={t}")


if __name__ == "__main__":
    main()
