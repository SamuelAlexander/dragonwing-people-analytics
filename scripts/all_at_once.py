#!/usr/bin/env python3
"""Each stream's FPS while every stream was running, from the logs scripts/streams.sh leaves.

    python3 scripts/all_at_once.py results/bench/s11 11

streams.sh starts its streams a second apart, and they finish apart too, so a stream's own
average covers seconds when it had more of the board to itself. This counts only the window
from the last stream's first frame to the first stream's last one. It reads
<folder>/fps_<n>.csv (people_app.py --fps-log: clock time, frames so far, once a second).
"""
import glob
import os
import re
import sys


def frames_at(rows, t):
    """Frames done at clock time t, on a straight line between the two samples around it."""
    for (t0, f0), (t1, f1) in zip(rows, rows[1:]):
        if t0 <= t <= t1:
            return f0 + (f1 - f0) * (t - t0) / ((t1 - t0) or 1)
    raise ValueError(f"no sample around {t}")


def main() -> None:
    folder, n = sys.argv[1], int(sys.argv[2])
    files = sorted(glob.glob(os.path.join(folder, "fps_*.csv")),
                   key=lambda p: int(re.search(r"fps_(\d+)", p).group(1)))
    runs = [[(float(a), int(b)) for a, b in (ln.split(",") for ln in open(p) if ln.strip())] for p in files]
    ran = sum(len(r) >= 2 for r in runs)
    if ran < n:
        sys.exit(f"all at once: only {ran} of {n} streams ran")
    start, end = max(r[0][0] for r in runs), min(r[-1][0] for r in runs)
    if end - start < 5:
        sys.exit(f"all at once: the streams overlap for only {end - start:.1f} s")
    fps = [(frames_at(r, end) - frames_at(r, start)) / (end - start) for r in runs]
    print(f"all {len(fps)} at once for {end - start:.1f} s: slowest {min(fps):.1f}, "
          f"mean {sum(fps) / len(fps):.1f}, fastest {max(fps):.1f} FPS")


if __name__ == "__main__":
    main()
