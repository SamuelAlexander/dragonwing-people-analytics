#!/usr/bin/env python3
"""MOT17 scores with an older scene file next to the current one, both scored the same way.

    python3 scripts/geometry_compare.py OLD_CONFIG_DIR > results/mot17-geometry.log

OLD_CONFIG_DIR holds mot17-04.yaml, mot17-09.yaml and mot17-02.yaml as they were (for
example from `git show <commit>:configs/mot17-04.yaml`).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mot_eval  # noqa: E402
from scene import SceneConfig  # noqa: E402

old_dir = sys.argv[1]
real_load = SceneConfig.load
print(f"# scripts/geometry_compare.py: old scene files vs configs/, same scoring (mot_eval.cut_alike)")
for seq in ("mot17-04", "mot17-09", "mot17-02"):
    for label, path in (("old", os.path.join(old_dir, f"{seq}.yaml")),
                        ("new", os.path.join(HERE, "..", "configs", f"{seq}.yaml"))):
        SceneConfig.load = classmethod(lambda cls, _p, path=path: real_load.__func__(cls, path))
        rows = {r["kind"]: r for r in mot_eval.evaluate(seq)}
        print(f"{seq} {label}: zone true {rows['zone_mean']['truth']} app {rows['zone_mean']['app']}"
              f" within_1_pct={rows['zone_within_1_pct']['app']}"
              f" line found {rows['line_matched']['app']} of {rows['line_matched']['truth']}"
              f" extra {rows['line_extra']['app']}")
# The old MOT17-04 zone as first published: truth and app boxes cut by the frame scored
# differently (no cut_alike), which is how its 83 % came about.
SceneConfig.load = classmethod(lambda cls, _p: real_load.__func__(cls, os.path.join(old_dir, "mot17-04.yaml")))
real_cut, mot_eval.cut_alike = mot_eval.cut_alike, lambda b: b
rows = {r["kind"]: r for r in mot_eval.evaluate("mot17-04")}
print(f"mot17-04 old, scored as first published (no cut_alike): within_1_pct={rows['zone_within_1_pct']['app']}")
mot_eval.cut_alike = real_cut
SceneConfig.load = real_load
