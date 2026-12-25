"""The photo for the brand covers (media/brand.json: thumbnail, social preview, Hackster
cover): the store entrance at the moment a shopper walks in over the counting line, with
the app's own scene drawn for the crop (brand_v4.draw_scene, fine.Overlay with a window,
so its labels are placed inside the crop).

    thumb(w, h) -> a Pillow RGB image of w x h
"""
from __future__ import annotations

import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import brand_v4 as B  # noqa: E402
from hud import clock_text  # noqa: E402
from replay import load_frames  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402

SCENE, AT, FOCUS = "store-door", 12.6, 0.30      # video time (s) and the crop's center (share of the width)


def _frame():
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{SCENE}.yaml"))
    mon = PeopleMonitor(cfg)
    for t, fr in load_frames(os.path.join(ROOT, "results", SCENE, "tracks.jsonl")):
        mon.update(t, fr)
        if t >= AT:
            break
    cap = cv2.VideoCapture(os.path.join(ROOT, "test-data", SCENE, "clip.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * cap.get(cv2.CAP_PROP_FPS)))
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"brand_photos: cannot read {SCENE} at {t:.2f} s")
    return B.bgr_to_pil(img), mon.scene(), cfg, t


def thumb(w: int, h: int):
    img, sc, cfg, t = _frame()
    W, H = img.size
    cw = min(W, round(H * w / h))
    ch = min(H, round(cw * h / w))
    x0 = int(min(max(0, FOCUS * W - cw / 2), W - cw))
    y0 = (H - ch) // 2
    pic = B.draw_scene(img, sc, cfg.camera, clock_text(t), osd=False, window=(x0, y0, x0 + cw, y0 + ch),
                       s=cw / 1600 * 1.6)
    return pic.resize((w, h), B.Image.LANCZOS)
