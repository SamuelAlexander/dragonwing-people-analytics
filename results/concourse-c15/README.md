# Concourse at a lower detection threshold (2026-12-10)

Board run, IQ-9075, QIM SDK 2.1 container, governor at its default (schedutil):

    python3 scripts/people_app.py --scene configs/concourse.yaml \
        --input test-data/concourse/clip.mp4 --output results/concourse-c15/concourse.mp4 \
        --log results/concourse-c15/tracks.jsonl --confidence 15
    frames=1422 wall=17.1s end-to-end=83.1 FPS

People in the "floor" zone at the hand-counted times (27, 36, 45, 54 s), replayed through
scene.py with no further confidence filter (`counts.log`). A run at 20 gave the same counts
as 15; its log was not kept. This table uses the first zone I drew:

| Threshold | 27 s | 36 s | 45 s | 54 s |
|---|---|---|---|---|
| 30 (the scene's) | 9 | 10 | 11 | 10 |
| 15 | 9 | 10 | 12 | 10 |
| Hand count | 17 to 19 | 16 to 18 | 16 to 18 | 15 to 18 |

The same two runs on the zone as it is now (`configs/concourse.yaml`, redrawn smaller on 2026-12-10), with the
hand count of that zone:

| Threshold | 27 s | 36 s | 45 s | 54 s |
|---|---|---|---|---|
| 30 (the scene's) | 9 | 9 | 11 | 8 |
| 15 | 9 | 8 | 10 | 8 |
| Hand count | 13 to 15 | 8 to 10 | 9 to 10 | 12 to 14 |

At most 18 tracked boxes in any frame of the whole clip at 15. The people missed stand at
the back of the zone, the smallest in the shot; the boxes the app does find in the zone at
36 s are 0.061 to 0.206 of the frame tall. The threshold is not the cause; the most likely
one is the input resolution (untested: tiling would show it).
