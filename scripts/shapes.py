"""The video shapes every clip is rendered in, and the helpers the renderers share.

    16x9  1920x1080  YouTube
    4x3   1440x1080  the README and anything embedded in Markdown
    4x5   1080x1350  LinkedIn, X and other feeds
    9x16  1080x1920  Reels, Shorts, TikTok: every caption, number, label and the people
                     inside the safe zone (220 px clear at the top, 440 at the bottom,
                     60 on the left, 140 on the right, where the platform's buttons sit)

Each shape is composed for itself (cards and numbers move into bands, the picture is
cropped round the scene's geometry), never letterboxed or blindly center-cropped.
"""

from __future__ import annotations

import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

SIZES = {"16x9": (1920, 1080), "4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}
SAFE = (60, 220, 1080 - 140, 1920 - 440)          # 9:16: x1, y1, x2, y2 of the safe zone
FPS = 30


def out_path(prefix: str, shape: str) -> str:
    return f"{prefix}_{shape}.mp4"


def picture(frame: np.ndarray, w: int, h: int, focus: float, cols=(0, None)) -> np.ndarray:
    """The frame cropped to w:h and scaled to w x h. The crop keeps the full height when
    it can; horizontally it puts `focus` (normalized x of what matters) at the middle of
    the output columns `cols` (the safe columns on 9:16), as far as the frame allows."""
    fh, fw = frame.shape[:2]
    cw = min(fw, int(round(fh * w / h)))
    ch = min(fh, int(round(cw * h / w)))
    c1, c2 = cols[0], (cols[1] if cols[1] is not None else w)
    x0 = focus * fw - (c1 + c2) / 2 * cw / w
    x0 = int(np.clip(x0, 0, fw - cw))
    y0 = (fh - ch) // 2
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)


def paste_bgr(canvas: Image.Image, bgr: np.ndarray, x: int, y: int) -> None:
    canvas.paste(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), (x, y))


def wrap(d: ImageDraw.ImageDraw, text: str, f, width: float, sep: str = " ") -> list[str]:
    """Greedy word wrap; keeps the text's own line breaks."""
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(sep):
            cand = word if not line else line + sep + word
            if line and d.textlength(cand, font=f) > width:
                out.append(line + (sep.rstrip() if sep != " " else ""))
                line = word
            else:
                line = cand
        out.append(line)
    return out


def show_safe(img: np.ndarray | Image.Image) -> Image.Image:
    """A copy of a 9:16 frame with the unsafe margins shaded and the zone outlined."""
    im = img.copy() if isinstance(img, Image.Image) else Image.fromarray(img)
    shade = Image.new("RGBA", im.size, (255, 0, 0, 0))
    d = ImageDraw.Draw(shade)
    x1, y1, x2, y2 = SAFE
    W, H = im.size
    for box in [(0, 0, W, y1), (0, y2, W, H), (0, y1, x1, y2), (x2, y1, W, y2)]:
        d.rectangle(box, fill=(255, 0, 0, 70))
    d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40, 255), width=4)
    return Image.alpha_composite(im.convert("RGBA"), shade).convert("RGB")


class Encoder:
    def __init__(self, path: str, size: tuple[int, int]):
        self.size = size
        self.p = subprocess.Popen(
            [os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-threads", os.environ.get("X264_THREADS", "4"), "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE)

    def write(self, rgb) -> None:
        a = np.asarray(rgb)
        assert a.shape[1] == self.size[0] and a.shape[0] == self.size[1], (a.shape, self.size)
        self.p.stdin.write(a.tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


def title_frame(shape: str, title: str, sub: str, *_, key: str | None = None,
                lines: int | None = None) -> np.ndarray:
    """The brand's title card for this shape (layouts.title_card: bone title, its key words
    in copper, the mark placed by the layout), as an RGB array."""
    B = _brand()
    L, T, size = B.L, B.L.T, SIZES[shape]
    W, H = size
    if lines is None:
        return np.asarray(L.title_card(title, sub, size, key=key, seed=B.SEED).convert("RGB"))
    # layouts.title_card with a limit on the title's lines, which it doesn't take
    name, x, ts, max_w, mid = (("lap", round(W * 0.075), H * 0.165, W * 0.56, H * 0.455) if W >= H
                               else ("tall", round(W * 0.085), W * 0.18, W * 0.83, H * 0.40))
    img = L.ground(size, name, seed=B.SEED)
    y = L._centred(size, x, title, sub, ts, max_w, mid, key=key, max_lines=lines)
    bottom, _, tsz = L._block(img, x, y, title, sub, ts, max_w, "title card", key=key, max_lines=lines)
    if W >= H:
        T.paste_mark(img, W - x, H - x, "r")
    else:
        T.paste_mark(img, x, min(L.safe_line(H), bottom + L.typo.LEAD * tsz + T.mark_size(W, H)[0]), "l")
    return np.asarray(img.convert("RGB"))


# ------------------------------------------------------------------ Sam's mark (brand v4)
# The studio's brand (brand_v4.py imports it live): the corner bug on footage, 3.5 % of the
# frame's SHORT side at 35 %, white or black by the corner's luma, eased on video; the mark
# on a brand ground in bone at 85 % (ground=True). One mark per frame, bottom right; on 9:16
# bottom right of the safe zone.
_B = []


def _brand():
    """brand_v4 (the studio's brand, imported live), or None on a machine without the
    studio folder: the app's own tools (replay.py stills, footprints.py) then skip the mark."""
    if not _B:
        try:
            import brand_v4
            _B.append(brand_v4)
        except SystemExit:
            _B.append(None)
    return _B[0]


def _bug_geom(W, H, shape, frac=0.035, margin=0.03):
    """Where the corner mark goes: (x2, y2) of its ink, and its height."""
    S = min(W, H)
    mark_h = frac * S
    if shape == "9x16":
        return SAFE[2] - margin * S, SAFE[3] - margin * S, mark_h
    return W - margin * S, H - margin * S, mark_h


def corner_luma(im: Image.Image, shape: str) -> float:
    from PIL import ImageStat
    x2, y2, h = _bug_geom(*im.size, shape)
    w = h * 104 / 117.779
    return ImageStat.Stat(im.convert("L").crop((round(x2 - w), round(y2 - h), round(x2), round(y2)))).mean[0] / 255


class BugShade:
    """The mark's shade for video (0 white, 1 black), as the studio's tokens.BugShade: flips
    to black above luma 0.65 and back below 0.55, easing over 12 frames. reset() at a cut."""

    def __init__(self, frames: int = 12):
        self.frames = frames
        self.reset()

    def reset(self) -> None:
        self.target = self.weight = None

    def __call__(self, im: Image.Image, shape: str) -> float:
        luma = corner_luma(im, shape)
        if self.target is None:
            self.target = self.weight = 1.0 if luma > 0.6 else 0.0
        elif self.target == 0.0 and luma > 0.65:
            self.target = 1.0
        elif self.target == 1.0 and luma < 0.55:
            self.target = 0.0
        step = 1.0 / max(1, self.frames)
        self.weight += max(-step, min(step, self.target - self.weight))
        return self.weight


def bug(img, shape: str, shade: BugShade | None = None, alpha: float = 0.35, ground: bool = False):
    """The corner mark, bottom right (of the safe zone on 9:16). On footage: the bug, white
    over a dark corner and black over a light one (pass a BugShade for video). ground=True:
    the corner is a brand ground (a card, a band, the dashboard), so the mark is solid bone
    at 85 %. Takes and returns a Pillow image or an RGB array (as given)."""
    B = _brand()
    if B is None:
        return img
    arr = not isinstance(img, Image.Image)
    im = Image.fromarray(np.ascontiguousarray(img)) if arr else img
    W, H = im.size
    x2, y2, h = _bug_geom(W, H, shape)
    if ground:
        B.T.paste_mark(im, x2, y2, side="r", h=h)
    else:
        size = round(h / 0.8935)
        mw = h * 104 / 117.779
        cx, top = x2 - mw / 2, y2 - h - (size - h) / 2
        w = shade(im, shape) if shade is not None else (1.0 if corner_luma(im, shape) > 0.6 else 0.0)
        if w < 1:
            B.T.paste_logo(im, cx, top, size, alpha * (1 - w), "white")
        if w > 0:
            B.T.paste_logo(im, cx, top, size, alpha * w, "black")
    return np.asarray(im) if arr else im


def bg_canvas(size: tuple[int, int], bg=None, name: str = "low") -> Image.Image:
    """A frame background: the brand's ground (v4; never under footage that fills the frame)."""
    return _brand().ground(size, name)


if __name__ == "__main__":
    # Stamp the corner mark onto finished images that no renderer here can redraw
    # (python3 scripts/shapes.py stamp FILE...). Run once per file: it does not check.
    import sys
    if sys.argv[1:2] != ["stamp"]:
        raise SystemExit("usage: shapes.py stamp FILE...")
    for path in sys.argv[2:]:
        im = Image.open(path).convert("RGB")
        bug(im, "")
        im.save(path, quality=90) if path.lower().endswith((".jpg", ".jpeg")) else im.save(path)
        print("stamped", path)
