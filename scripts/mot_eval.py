#!/usr/bin/env python3
"""Compare the app's counts with MOT17 ground truth.

MOT17 labels every pedestrian in every frame with a track ID that never swaps, so it
gives exact crossings and exact zone occupancy to compare against. Both sides go
through the same scene rules (scene.py): the ground-truth tracks give the true counts,
the board's track log gives the app's counts, and any gap is the detector and tracker.

    # once per sequence: a 1080p H.264 clip for the board and the ground truth as a track log
    python3 scripts/mot_eval.py prepare MOT17-04 --mot ~/Datasets/mot
    # on the board, as for any clip:
    #   people_app.py --scene configs/mot17-04.yaml --input test-data/mot17-04/clip.mp4 \\
    #       --log results/mot17-04/tracks.jsonl
    python3 scripts/mot_eval.py eval mot17-04       # writes results/mot17-04/eval.csv
    python3 scripts/mot_eval.py eval --check        # every MOT scene reproduces its eval.csv

The ground truth keeps every real person: pedestrians (class 1), people on a bicycle or
motorbike (class 2) and people standing still (class 7). The benchmark scores trackers
on pedestrians alone, but a people counter should count all three, and the detector sees
all three as "person". Mannequins and posters (class 8) and reflections (class 12) are
left out. Occluded people stay in: they are in the scene, and a counter should count them.

Line crossings are also matched one by one: a crossing by the app matches a true one on
the same line, in the same direction, within half a second. Unmatched true crossings
are misses; unmatched app crossings are extras.
The data is CC BY-NC-SA 3.0 and stays in the datasets folder; the clip and the
ground-truth log reach this repo only as symlinks.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import dataclasses
import glob
import io
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from replay import load_frames  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402

DATA = os.path.expanduser("~/Datasets/people-analytics/mot")
PEOPLE = {1, 2, 7}      # pedestrian, person on a vehicle, static person
MATCH_S = 0.5           # a crossing by the app matches a true one this close in time


def prepare(seq: str, mot: str) -> None:
    """Encode img1/ to clip.mp4 and gt.txt to gt.jsonl (the app's --log format)."""
    labels = glob.glob(os.path.join(mot, "MOT17Labels", "train", f"{seq}-*", "gt", "gt.txt"))
    if not labels:
        raise SystemExit(f"no MOT17 ground truth for {seq} under {mot}/MOT17Labels")
    num = seq.split("-")[1]
    imgs = os.path.join(mot, "MOT16", "train", f"MOT16-{num}", "img1")
    ini = configparser.ConfigParser()
    ini.read(os.path.join(os.path.dirname(os.path.dirname(labels[0])), "seqinfo.ini"))
    info = ini["Sequence"]
    fps, w, h, n = int(info["frameRate"]), int(info["imWidth"]), int(info["imHeight"]), \
        int(info["seqLength"])
    if len(os.listdir(imgs)) != n:
        raise SystemExit(f"{imgs}: {len(os.listdir(imgs))} frames, labels say {n}")

    out = os.path.join(DATA, seq.lower())
    os.makedirs(out, exist_ok=True)
    clip = os.path.join(out, "clip.mp4")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-framerate", str(fps), "-i", os.path.join(imgs, "%06d.jpg"),
                    # JPEG frames are full range; the board's decoder takes only
                    # limited-range BT.709, as cameras and stock clips deliver it
                    "-vf", "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p",
                    "-color_range", "tv", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:v", "libx264", "-profile:v", "high", "-x264-params",
                    "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
                    "-crf", "16", "-g", str(fps), clip], check=True)

    frames: dict[int, list] = {i: [] for i in range(1, n + 1)}
    for row in csv.reader(open(labels[0])):
        f, tid, x, y, bw, bh, flag, cls = (int(row[0]), int(row[1]), *map(float, row[2:6]),
                                           int(row[6]), int(row[7]))
        if cls not in PEOPLE:
            continue
        # clip to the frame, as a detector box would be
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + bw, w), min(y + bh, h)
        if x1 <= x0 or y1 <= y0:
            continue
        frames[f].append([tid, "person", 100.0, round(x0 / w, 4), round(y0 / h, 4),
                          round((x1 - x0) / w, 4), round((y1 - y0) / h, 4)])
    with open(os.path.join(out, "gt.jsonl"), "w") as g:
        for i in range(1, n + 1):
            pts = round((i - 1) * 1e9 / fps)
            g.write(json.dumps({"pts": pts, "ts": pts, "boxes": frames[i]}) + "\n")

    link = os.path.join(ROOT, "test-data", seq.lower())
    os.makedirs(link, exist_ok=True)
    for name in ("clip.mp4", "gt.jsonl"):
        dst = os.path.join(link, name)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.join(out, name), dst)
    print(f"{seq}: {n} frames at {fps} FPS, {w}x{h} -> {out}")


CUT_Y = 0.98   # a box ending below this was cut by the frame bottom


def cut_alike(box):
    """The same box bottom for a person cut by the frame, truth or app. MOT17's boxes for
    such a person end at exactly 1.0, the detector's at 0.98 to 0.999; left as they are, a
    zone edge at 1.0 puts the first outside and the second inside. Both go to 0.999."""
    if box.y + box.h >= CUT_Y:
        return dataclasses.replace(box, h=0.999 - box.y)
    return box


def _run(log: str, cfg: SceneConfig) -> tuple[list[dict], PeopleMonitor, list[tuple]]:
    """Per frame each zone's smoothed count; the monitor; the crossings as
    (frame index, line, direction). Truth and app logs go through the same steps."""
    m = PeopleMonitor(cfg)
    per_frame, crossings = [], []
    for i, (t, frame) in enumerate(load_frames(log)):
        frame.boxes = [cut_alike(b) for b in frame.boxes]
        for e in m.update(t, frame):
            if e["event"] == "line_cross":
                crossings.append((i, e["line"], e["direction"]))
        per_frame.append({z.rule.name: z.count for z in m.zones})
    return per_frame, m, crossings


def _match(truth: list[tuple], app: list[tuple], window: int) -> int:
    """Crossings matched one to one: same line and direction, within `window` frames,
    closest pairs first."""
    pairs = sorted((abs(a[0] - g[0]), gi, ai) for gi, g in enumerate(truth)
                   for ai, a in enumerate(app)
                   if g[1:] == a[1:] and abs(a[0] - g[0]) <= window)
    used_g, used_a = set(), set()
    for _, gi, ai in pairs:
        if gi not in used_g and ai not in used_a:
            used_g.add(gi)
            used_a.add(ai)
    return len(used_g)


def evaluate(scene: str, hold_s: float | None = None) -> list[dict]:
    cfg = SceneConfig.load(os.path.join(ROOT, "configs", f"{scene}.yaml"))
    if hold_s is not None:                  # the hold ablation: same scene, another hold time
        for r in cfg.lines:
            r.hold_s = hold_s
    gt_frames, gt, gt_x = _run(os.path.join(ROOT, "test-data", scene, "gt.jsonl"), cfg)
    app_frames, app, app_x = _run(os.path.join(ROOT, "results", scene, "tracks.jsonl"), cfg)
    if abs(len(gt_frames) - len(app_frames)) > 2:
        raise SystemExit(f"{scene}: {len(gt_frames)} ground-truth frames, "
                         f"{len(app_frames)} in the app's log")
    n = min(len(gt_frames), len(app_frames))
    rows = []
    for ls_gt, ls_app in zip(gt.lines, app.lines):
        for d in ("in", "out"):
            rows.append({"kind": f"line_{d}", "target": ls_gt.rule.name,
                         "truth": ls_gt.line.counts[d], "app": ls_app.line.counts[d],
                         "frames": n})
    if gt_x or app_x:
        fps = n / max(gt.status()["t"], 1e-6)
        matched = _match(gt_x, app_x, round(MATCH_S * fps))
        rows.append({"kind": "line_matched", "target": "all", "truth": len(gt_x),
                     "app": matched, "frames": n})
        rows.append({"kind": "line_missed", "target": "all", "truth": 0,
                     "app": len(gt_x) - matched, "frames": n})
        rows.append({"kind": "line_extra", "target": "all", "truth": 0,
                     "app": len(app_x) - matched, "frames": n})
    for z in cfg.zones:
        diffs = [app_frames[i][z.name] - gt_frames[i][z.name] for i in range(n)]
        truth = [gt_frames[i][z.name] for i in range(n)]
        rows.append({"kind": "zone_mean", "target": z.name,
                     "truth": round(statistics.mean(truth), 2),
                     "app": round(statistics.mean(app_frames[i][z.name] for i in range(n)), 2),
                     "frames": n})
        rows.append({"kind": "zone_mae", "target": z.name, "truth": 0,
                     "app": round(statistics.mean(abs(d) for d in diffs), 2), "frames": n})
        rows.append({"kind": "zone_within_1_pct", "target": z.name, "truth": 100,
                     "app": round(100 * sum(abs(d) <= 1 for d in diffs) / n, 1), "frames": n})
        rows.append({"kind": "zone_exact_pct", "target": z.name, "truth": 100,
                     "app": round(100 * sum(d == 0 for d in diffs) / n, 1), "frames": n})
        rows.append({"kind": "zone_max_err", "target": z.name, "truth": 0,
                     "app": max(abs(d) for d in diffs), "frames": n})
    return rows


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, ["kind", "target", "truth", "app", "frames"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("seq", help="for example MOT17-04")
    p.add_argument("--mot", default=os.path.expanduser("~/Datasets/mot"))
    e = sub.add_parser("eval")
    e.add_argument("scene", nargs="?", help="for example mot17-04")
    e.add_argument("--check", action="store_true")
    e.add_argument("--hold", type=float, default=None,
                   help="override every line's hold_s and print the rows (eval.csv untouched)")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.seq, a.mot)
        return
    if a.check:
        bad = 0
        for path in sorted(glob.glob(os.path.join(ROOT, "results", "mot17-*", "eval.csv"))):
            scene = os.path.basename(os.path.dirname(path))
            if to_csv(evaluate(scene)) != open(path).read():
                print(f"{scene}: eval.csv does not reproduce")
                bad += 1
            else:
                print(f"ok results/{scene}/eval.csv reproduces")
        sys.exit(1 if bad else 0)
    if a.hold is not None:
        print(f"# mot_eval.py eval {a.scene} --hold {a.hold}")
        print(to_csv(evaluate(a.scene, a.hold)), end="")
        return
    text = to_csv(evaluate(a.scene))
    open(os.path.join(ROOT, "results", a.scene, "eval.csv"), "w").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
