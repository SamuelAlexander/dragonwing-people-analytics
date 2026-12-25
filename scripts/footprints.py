#!/usr/bin/env python3
"""Where do people actually walk? Plots every tracked foot point from a raw track log
(people_app.py --log) over one frame of the clip, with the scene's zones and lines.

Draw zones where the dots gather and lines across the paths the dots follow, inside
the area where they are dense (outside it the detector misses people, too small or
too dark, and a line there misses crossings).

    python3 scripts/footprints.py results/door/tracks.jsonl --video door.mp4 \\
        --scene configs/door.yaml --out results/door/footprints.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import SceneConfig  # noqa: E402
from shapes import bug  # noqa: E402

FONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts",
                    "Montserrat-SemiBold.ttf")
AZURE, AQUA = (30, 158, 255), (84, 220, 232)       # brand v4 footage set: counted, zones and lines
HAZE, TEXT_2 = (111, 144, 138), (172, 190, 185)    # the grid and its labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--video", required=True)
    ap.add_argument("--scene", help="draw this scene's zones and lines too")
    ap.add_argument("--at", type=float, default=0.0, help="background frame time (s)")
    ap.add_argument("--out", default="footprints.jpg")
    ap.add_argument("--size", help="scale the picture to WxH, e.g. 1280x720")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.at * 1000)
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {a.video}")
    h, w = img.shape[:2]
    img = (img * 0.55).astype(np.uint8)
    # every tracked foot point, one color (azure, the brand's color for what the app counts)
    dots = np.zeros((h, w), np.uint8)
    for line in open(a.log):
        for tid, label, conf, x, y, bw, bh in json.loads(line)["boxes"]:
            if label == "person":
                fx, fy = int((x + bw / 2) * w), int(min(0.999, y + bh) * h)
                cv2.circle(dots, (fx, fy), 3, 255, -1, cv2.LINE_AA)
    k = (dots.astype(np.float32) / 255 * 0.9)[:, :, None]
    img = (img * (1 - k) + np.array(AZURE[::-1], np.float32) * k).astype(np.uint8)
    for i in range(1, 10):                       # tenths, to read coordinates off
        x, y = int(w * i / 10), int(h * i / 10)
        cv2.line(img, (x, 0), (x, h), HAZE[::-1], 1)
        cv2.line(img, (0, y), (w, y), HAZE[::-1], 1)
    pil = Image.fromarray(img[:, :, ::-1].copy())
    d = ImageDraw.Draw(pil)
    f = ImageFont.truetype(FONT, 26)
    for i in range(1, 10):
        d.text((int(w * i / 10) + 6, 10), f".{i}", font=f, fill=TEXT_2)
        d.text((8, int(h * i / 10) - 34), f".{i}", font=f, fill=TEXT_2)
    if a.scene:                                  # the scene's zones and lines, as the app draws them
        cfg = SceneConfig.load(a.scene)
        try:
            import brand_v4 as B
            o = B.F.Overlay(pil)
            for z in cfg.zones:
                o.zone([(x * w, y * h) for x, y in z.polygon])
            for ln in cfg.lines:
                o.count_line((ln.a[0] * w, ln.a[1] * h), (ln.b[0] * w, ln.b[1] * h))
            pil = o.render()
        except SystemExit:                       # no studio folder: plain aqua strokes
            for z in cfg.zones:
                d.polygon([(x * w, y * h) for x, y in z.polygon], outline=AQUA, width=4)
            for ln in cfg.lines:
                d.line([(ln.a[0] * w, ln.a[1] * h), (ln.b[0] * w, ln.b[1] * h)], fill=AQUA, width=6)
    if a.size:
        pil = pil.resize(tuple(int(v) for v in a.size.split("x")), Image.LANCZOS)
    bug(pil, "").save(a.out, quality=88)                                  # + mark
    print("wrote", a.out)


if __name__ == "__main__":
    main()
