#!/usr/bin/env python3
"""Median person-box height per scene (fraction of the frame), from each track log.

    python3 scripts/box_heights.py > results/box_heights.log
"""
import glob
import json
import statistics

print("# median person-box height (fraction of the frame) per scene, from results/<scene>/tracks.jsonl, confidence >= 30")
for p in sorted(glob.glob("results/*/tracks.jsonl")):
    s = p.split("/")[1]
    if s.startswith("mot") or s.endswith("c15"):
        continue
    hs = [b[6] for line in open(p) for b in json.loads(line)["boxes"] if b[1] == "person" and b[2] >= 30]
    print(f"{s} median_height={statistics.median(hs):.3f} boxes={len(hs)}")
