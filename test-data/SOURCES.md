# Test data sources and terms

Video files are not committed (see `.gitignore`): the stock licenses allow modified use
but not redistributing the raw files, so this file links each clip's page and records
how the local copy was made. Download a clip from its page to rerun a scene.

## Licenses (read 2026-12-09)

- Pexels license, https://www.pexels.com/license/ : free to use and modify, no attribution
  required. Not allowed: showing identifiable people in a bad light or in a way they may
  find offensive, and selling or redistributing unaltered copies (for example on other
  stock sites). The guide's overlays therefore use neutral words ("in queue", "dwell over
  20 s", "two through together"), never "loitering" or "evading".
- Pixabay Content License, https://pixabay.com/service/license-summary/ : free to use and
  modify, no attribution required. Not allowed: distributing the content as is (standalone),
  and using recognizable people in a way that is immoral, illegal or offensive.

## Clips

Downloaded 2026-12-09, 1080p files from Pexels, 720p from Pixabay. Each scene reads its
clip from `test-data/<scene>/clip.mp4` (not committed).

| Scene | Clip page | Author | Length | Used for |
|---|---|---|---|---|
| queue | https://www.pexels.com/video/27778672/ "A security checkpoint at an airport with people walking through" | Martyn (Pexels) | 28 s | Queue zone, estimated wait |
| waiting-room | https://www.pexels.com/video/14936153/ "People at the Terminal" | khanhhoangminh (Pexels) | 40 s | Waiting-area occupancy, long waits |
| counter (withdrawn) | https://pixabay.com/videos/passengers-people-crowd-terminal-204452/ | phlyingdoctor (Pixabay) | first 17 s of 35 s | Withdrawn 2026-12-09: the clip is sped up (walkers cover 1.65 body heights a second, against 0.38 to 0.71 in the real-time clips; `scripts/pace.py`), so its times are wrong |
| gate | https://www.pexels.com/video/39361689/ "Busy Train Station Terminal with Passengers" | DRECTOR (Pexels) | 16 s | Gate crossings, two through together |
| door | https://www.pexels.com/video/2985409/ "People Spending Time Inside A Mall" | Joshua (Pexels) | 86 s | Station entrance in and out |
| terminal | https://www.pexels.com/video/28101563/ "A large airport with people walking around" | Name missing: I did not note it. The clip page credits the author | 15 s | Passengers through to departures |
| concourse | https://www.pexels.com/video/13067503/ "Train Station in Edinburgh" | Martyn (Pexels) | 57 s | People on a station concourse |
| store-door | https://www.pexels.com/video/6641527/ "People Going inside a Store with Automatic Sliding Doors" | Casey (Pexels) | 20 s | Shoppers through a store's doors |

## AI-generated clip

| Scene | Made with | Length | Used for |
|---|---|---|---|
| doorway | Plain figures staged in Blender (camera, paths and timing), painted by the video model HappyWan (Alibaba) at 720p through the Runway API, 2026-12-25 | 5 s, 24 FPS | How the rule for two people through together works |

Every picture and video made from it carries a small "AI-generated" label. It shows how the rule works;
no accuracy figure in this guide comes from it. Runway's terms (updated 2026-10-23, read 2026-12-25) claim no
ownership of the output and allow commercial use: https://runway.com/terms-of-use

Every stock clip is checked for real time before use: `scripts/pace.py` on its board track log
(walkers cover about 0.4 to 0.7 of their height a second in real time; a sped-up clip shows
well over 1), and frames 0.2 s apart by eye.

## MOT17 (ground truth)

MOT17 training sequences from https://motchallenge.net/data/MOT17/ , CC BY-NC-SA 3.0
(attribution, non-commercial, share alike). Citation: A. Milan, L. Leal-Taixé, I. Reid,
S. Roth, K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831.
Frames from MOT16.zip (MOT17 reuses them), labels from MOT17Labels.zip, downloaded
2026-12-09. `scripts/mot_eval.py prepare` makes `test-data/mot17-*/clip.mp4` and
`gt.jsonl` (not committed).

| Sequence | Scene | Length | Shown? |
|---|---|---|---|
| MOT17-04 | Pedestrian street at night, from a first floor | 35 s, 30 FPS | Yes, with attribution: the benchmark lists no third-party source |
| MOT17-09 | Shopfront at eye level | 18 s, 30 FPS | Yes, with attribution: no third-party source listed |
| MOT17-02 | People crossing a large square | 20 s, 30 FPS | No, counts only: the benchmark took it from a Vimeo video (vimeo.com/60139361) whose own terms may apply |
