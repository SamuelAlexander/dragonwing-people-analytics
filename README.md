# People analytics with Qualcomm IMSDK: a YAML file per scene

Queues, waiting rooms, shop doors and station halls from the same pipeline, with ten 1080p streams at once on the board.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04; a USB webcam for the live mode  
**Software:** Qualcomm IMSDK 2.1, the Docker image with its Python App Builder  
**Model:** YOLOX w8a8 from Qualcomm's IMSDK samples, no training  
**Difficulty:** Intermediate  
**Time:** About 2 hours, most of it downloads (the IMSDK container is 1 GB)  
**Repository:** https://github.com/SamuelAlexander/dragonwing-people-analytics

![Eight seconds of four camera views running at once on the board, tiled two by two above a dashboard: people walking through the front lanes of an airport security queue, people seated in an airport waiting area, shoppers walking into a store past a counting line on the pavement, and passengers walking along a departures hall past a slanted counting line. Zones are cyan areas with a solid edge and counting lines are cyan. People the scene counts get a blue box with their time in the zone, and everyone else light corner marks. In the waiting area, where a stay has a 20-second limit, the box and the time are amber while the timer runs. Nobody passes the limit in these eight seconds; a stay that did would turn red. The dashboard lists each camera's numbers and the latest events, such as one in at the doors, one in at the hall and a person leaving the queue after 0:02](images/hero.gif)

## The problem

How long is the queue, and how long will I wait in it? How many people are in the waiting room, and has anyone been there too long? How many went through that door, and did two go in together? These are usually sold as separate camera products, but each comes down to following people and checking where they stand against a few zones and lines.

This guide builds that once, on Qualcomm's Intelligent Multimedia SDK (IMSDK), and puts everything that changes from scene to scene into a YAML file of about a dozen lines. A new scene means drawing on a frame, not writing code.

You'll learn how to:

- turn IMSDK's tracked boxes into counts that survive the tracker's mistakes
- draw zones, counting lines and timers where the detector can keep up
- check the counts by hand and against MOT17's labeled ground truth, so you know how far to trust them
- send events over MQTT, and run ten 1080p streams by using both NPU cores

## See it in action

The clip at the top is four scenes running at the same time on the board, a copy of the app and a YAML file for each. `scripts/render_hero.py` drew the picture afterwards from the app's own track logs.

![An airport waiting area. Boxes around seated people are amber with a running timer, then the box of a person at the right turns red with the label Over 0:20, and the panel's Over 0:20 count goes from 0 to 1](images/waiting-alert.gif)

**A stay that passes its limit.** Boxes are amber while the timer runs and red past 20 seconds, a limit I cut to fit a short clip. The label says "Over 0:20" and nothing about why: the app measures where people stand and for how long.

![A shop's sliding doors with a counting line on the pavement. Shoppers walk in across it and the panel counts them in](images/store-door.gif)

**People in and out.** Over the whole clip the app counts 4 in and 1 out, the same as my hand count.

![Eight seconds of four more views: the security queue, a station entrance seen from above with a counting line across a busy atrium, a station concourse under a glass roof, and the store's sliding doors](images/wall-b.gif)

**Harder scenes.** The station entrance and the concourse are busy, and people are small. Neither is a count to trust yet, and Results shows by how much.

The footage in this section is free stock from Pexels (credits at the end).

## How this works

![How it works, in three panels of one card per step with where it runs. Left, four camera frames, up to 10 streams at 1080p, and under them the scene files: queue.yaml, waiting-room.yaml, gate.yaml and terminal.yaml and more. Middle, the Dragonwing IQ-9075 running Qualcomm IMSDK: v4l2h264dec decodes the H.264 video on the video codec; then, beside the video rail, qtimlvconverter resizes each frame to the model's input on the GPU, qtimltflite runs YOLOX on the NPU to find people, qtimlpostprocess turns its output into boxes and qtiobjtracker gives each person an ID on the CPU. Next comes scene.py, tagged as your code, which applies the scene file's zones, lines and timers, its rule written in amber and red: "Stay: timer runs", then "past 0:20: alert". qtimsgpub publishes the counts and events over MQTT, and the video goes on through qtivcomposer, which blends hud.py's layer onto it on the GPU, to v4l2h264enc. Right, the dashboard: each camera's last status in the board's MQTT log, 1 in the queue with a wait of 0:02 at CAM 01, 4 waiting at CAM 02 and 2 in, 0 out at CAM 04 Gates, and under them, reached by a red arrow, a solid red card "Over 0:20" for a stay in the CAM 02 waiting area at 0:21. Under the dashboard, the screen: the four-camera wall, with "Timers running" in amber for the CAM 02 waiting area](images/how-it-works.png)

On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).

Python never touches the pixels. It gets the tracked boxes, a few hundred bytes a frame. `scripts/scene.py` checks them against the scene's zones and lines and raises events, and `scripts/hud.py` draws a transparent layer that the GPU blends onto the video.

![Four numbered panels of the same nine seconds at a store entrance. 1, find the people: blue boxes on everyone the detector sees. 2, follow each person: each box gets a numbered tag and a short blue trail of where its feet have been. 3, feet against the line: the picture dimmed, only a dot at each person's feet, white behind the counting line on the pavement and blue once past it. 4, count: the app's overlay with a large In and Out panel that ticks up to 4 in and 1 out as two shoppers walk in and one walks out](images/pipeline.gif)

The stages at the store's doors: the detector's boxes, the tracker's IDs, the foot points against the line, and the count. Watch panel 3: a person counts when their dot changes color and stays changed for a tenth of a second, not when their box touches the line.

| Element | Runs on | Job |
|---|---|---|
| `v4l2h264dec` | video codec | Decodes H.264 straight into hardware buffers |
| `qtimlvconverter` | GPU | Resizes each frame to the model's 640 x 640 input |
| `qtimltflite` | NPU | Runs YOLOX through the QNN delegate |
| `qtimlpostprocess` | CPU | Turns the model's output into labeled boxes |
| `qtiobjtracker` | CPU | Gives each box a track ID that follows it from frame to frame |
| `appsink`, `appsrc` | CPU | Hand the boxes to Python, and take its overlay layer back |
| `qtivcomposer` | GPU | Blends the overlay layer onto the video |
| `v4l2h264enc` | video codec | Compresses the result into the MP4 |
| `qtimlmetaparser`, `qtimsgpub` | CPU | Turn the tracks into JSON and publish them, with Python's events, to MQTT |

**Gotcha:** set `results` on `qtimlpostprocess`. By default it passes on only the 5 most confident detections per frame, so a queue of eight people loses three. The app sets 50, the maximum.

### A scene is a YAML file

This is the whole queue scene:

```yaml
name: queue
title: Security queue
camera: CAM 01
confidence: 30
zones:
  - name: queue
    label: In queue
    polygon: [[0.00, 0.70], [0.645, 0.70], [0.655, 1.04], [0.00, 1.04]]
    wait: true          # estimated wait = median stay of the last few people who left
    wait_last: 5
    min_stay_s: 1.5     # shorter stays are people cutting across a corner
    grace_s: 1.5        # a stay survives a missed detection this long
```

Coordinates are fractions of the frame, x from the left and y from the top, so a file works at any resolution. A person is in a zone when the bottom center of their box, roughly their feet, is inside the polygon. The ten files in `configs/` (plus three for MOT17) use five rules between them:

| Rule | What it reports | Scenes |
|---|---|---|
| Zone count | People standing in the zone now | queue, waiting room, concourse; counter and fitting room (scene files only, no footage) |
| Zone dwell | How long each person has been inside, and an event when a stay passes the limit | waiting room (unreliable, see What this doesn't do); counter and fitting room (scene files only) |
| Estimated wait | Median stay of the last few people who left the zone | queue (no real queue tested) |
| Line crossings | People in and out, ins minus outs, and an event when two go in through the same gate within a set time (shown on an AI-generated clip, never scored on real footage) | door, store door, gate, departures hall, doorway; fitting room (scene file only) |
| Capacity | An event when a zone's count, or a line's ins minus outs, goes above a set number | waiting room, concourse, fitting room |

Each event is a line of JSON. This is a shopper walking into the store:

![The store entrance with a shopper at the counting line, and beside them the JSON message the app sends: event line_cross, scene store-door, direction in, ins 3](images/event.jpg)

### Counts that survive the tracker

A track ID is not an identity. In a crowd the tracker can hand a person's ID to someone else, or give the same person a new ID after a moment behind a pillar. So the rules lean on what doesn't break:

![The store entrance dimmed, with only a dot and a short trail at each shopper's feet. The dots are white before the counting line and turn blue once past it, as the In count goes from 2 to 4](images/crossing.gif)

- **Zone counts ignore IDs.** The count is the number of feet inside the polygon now, as a median over half a second.
- **A crossing needs a whole walk.** The feet must be clearly past the line and stay past it for 0.1 s. On MOT17, that hold cut the false crossings from 11 to 2 and lost one true crossing (`results/mot17-hold.log`).
- **An ID that jumps people is ignored.** A box whose feet and head both move faster than anyone walks is an ID changing hands. Without this check the app counts six crossings at the ferry gates; it removes four, all of them false (`results/gate/swap-check.log`).
- **Waits are medians.** A stay survives short dropouts, and the queue's wait is the median of several stays.

## What you need

- A Dragonwing IQ-9075 EVK running Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device), and SSH access to it
- About 8 GB of free disk on the board: the container image takes 4.0 GB, Qualcomm's sample models and videos 778 MB and the seven clips 221 MB, plus room for the videos the app writes
- Test video: the stock clips in `test-data/SOURCES.md`, or your own H.264 footage from a fixed camera
- A computer with Python 3 and `ffmpeg` for Steps 4 and 5, with a virtual environment in the repository folder: `python3 -m venv .venv && . .venv/bin/activate && pip install pyyaml numpy opencv-python pillow`
- Optional: a USB webcam for Step 8

![A frame of six of the stock clips, labeled with their scene names: queue, waiting-room, store-door, terminal, concourse and gate](images/clips.jpg)

## Step 1: run IMSDK on Ubuntu in Docker

On the board:

1. Install Docker, git, curl and the MQTT broker for Step 6 (now, because the container needs its library when it starts).

   ```bash
   sudo apt update
   sudo apt install docker.io qcom-fastrpc1 mosquitto mosquitto-clients git curl
   ```

2. Add Qualcomm's device and environment files for the IQ-9075, from [Qualcomm's Docker page for image 2.1.0](https://imsdkdocs.qualcomm.com/archives/2.0.0/advanced/docker). They tell Docker what the container may use.

   ```bash
   sudo mkdir -p /etc/cdi /etc/docker/env
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
   ```

3. Pull the image, a 1 GB download that takes about 4 GB on disk, and Qualcomm's sample models and labels, which land in `~/Downloads/qimsdk_samples`:

   ```bash
   sudo docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:2.1.0
   curl -L -O https://raw.githubusercontent.com/qualcomm/sample-apps-for-qualcomm-linux/refs/heads/main/qualcomm-linux/scripts/download_artifacts_2.x.sh
   chmod +x download_artifacts_2.x.sh && ./download_artifacts_2.x.sh
   ```

   I tested with the image built on 2026-10-16; its digest is in `results/bench/README.md`.

   **Gotcha:** run the download script as yourself, not with `sudo` as Qualcomm's docs say, or the files land in `/root/Downloads`.

4. Clone this repository and start the container:

   ```bash
   git clone https://github.com/SamuelAlexander/dragonwing-people-analytics.git ~/projects/dragonwing-people-analytics
   cd ~/projects/dragonwing-people-analytics
   ./scripts/start_container.sh
   ```

   The container is named `qimsdk-people`. It sees this folder at `/home/qimsdk/people`, any USB webcam, and the board's MQTT library.

## Step 2: get the clips

Download each clip from its page in `test-data/SOURCES.md` (1080p where offered; skip `counter`, which I withdrew) and save it as `test-data/<scene>/clip.mp4` on the board, and on your computer for Steps 4 and 5. Their licenses don't let me include the files.

**Gotcha:** the board's hardware decoder refuses H.264 labeled `progressive-high`, which most stock clips use, and GStreamer stops before the first frame with "not-linked". The app relabels it as High with `capssetter`, and it decodes fine.

## Step 3: run a scene

On the board, run the queue scene on its clip inside the container:

```bash
sudo docker exec qimsdk-people python3 /home/qimsdk/people/scripts/people_app.py \
  --scene /home/qimsdk/people/configs/queue.yaml \
  --input /home/qimsdk/people/test-data/queue/clip.mp4 \
  --output /home/qimsdk/people/results/queue/queue.mp4 \
  --events /home/qimsdk/people/results/queue/events \
  --log /home/qimsdk/people/results/queue/tracks.jsonl
```

You get the annotated MP4, an `events.jsonl`, a JPEG snapshot of each notable event, and `tracks.jsonl`, the tracker's raw output for Steps 4 and 5. The line that starts with `frames=` is the speed; for the queue clip on my board, `frames=697 wall=6.1s end-to-end=113.7 FPS overlay=4.9 ms/frame` (start-up included, governor not pinned). `./scripts/run_scenes.sh` does the same for every scene that has a clip.

![The queue scene's output: the front lanes of an airport security queue as a cyan zone, a person walking through it in a blue box with their time, and In queue 1](images/queue.gif)

## Step 4: draw your own scene

Zones and lines belong where people walk and the detector sees them. Steps 4 and 5 run on your computer: clone the repository there too. The track logs from my board runs are in `results/`; for your own footage, run the app once with `--log` and copy the log across.

Plot every tracked foot point over a frame of the clip:

```bash
python3 scripts/footprints.py results/gate/tracks.jsonl --video test-data/gate/clip.mp4 \
  --scene configs/gate.yaml --out footprints.jpg
```

![The ferry terminal frame darkened, with every tracked foot point from the 16-second clip in blue: dense clusters on the gate exits where people stand, the cyan gate line drawn through them, and paths that turn left and right straight after the gates, with a grid of tenths to read coordinates from](images/footprints-gate.jpg)

Read the YAML's coordinates off the grid. The plot also shows why the ferry gate count fails (Results): people stand right on the gate exits, where the line has to go. What I learned from nine scenes:

- **Put lines across paths, past where people stand.** Wobbling feet look like crossings.
- **Stay where the dots are dense.** The detector misses small or dark people.
- **Start a zone below anything that hides legs.** A person behind a desk gets a box that ends at the desk's edge.
- **Cross every flow at a wide angle.** In the departures hall my first line was upright, along one of the two flows. Slanted, it crosses both and counts 5 in, where I count 5 or 6.
- **Keep zone edges off the frame bottom.** Stop at about 0.95 or run past it, to 1.04. `people_app.py` warns about an edge in between.

![The waiting area with its zone drawn as a cyan outline that follows two rows of seats and stops below the seat-back tops, with four amber boxes on the seated people](images/waiting-zone.jpg)

Where seats hide feet, draw around where the boxes end. My first zone here was a rectangle over the seats, and it also counted people walking behind them.

Then check the geometry on real output before going back to the board. `scripts/replay.py` re-runs a scene on a track log in about a second and renders frames with the overlay:

```bash
python3 scripts/replay.py results/gate/tracks.jsonl --scene configs/gate.yaml \
  --video test-data/gate/clip.mp4 --still 11 --out still.jpg
```

## Step 5: check the counts

Count by hand first. `scripts/evaluate.py --sheet` renders frames with the zones and lines but no detections, so the model's boxes don't steer you. This takes a frame every 5 s and crops each to the region `x0,y0,x1,y1`:

```bash
python3 scripts/evaluate.py queue --sheet 5 --crop 0,0.3,0.7,1.0 --start 5
```

Write what you count into `test-data/<scene>/handcount.csv`, one row per check (`test-data/queue/handcount.csv` is a full example):

```
kind,t,target,hand_min,hand_max
zone,5.0,queue,1,1
```

Then score the app:

```bash
python3 scripts/evaluate.py queue
```

A hand count is a range: the people clearly inside, and the most there could be. A zone check passes within a person of the range; a line count must fall inside it. `./verify` re-scores every hand count in this guide, and MOT17 (below) once `prepare` has made its ground truth.

### Against ground truth: MOT17

MOT17, a tracking benchmark, labels every person in every frame. Three of its sequences come from a fixed camera: a street at night (MOT17-04), a shopfront (MOT17-09) and a square (MOT17-02). They reuse the MOT16 frames, so you need the 2.0 GB MOT16 archive and the 10 MB of MOT17 labels, for non-commercial use (CC BY-NC-SA 3.0):

```bash
mkdir -p ~/Datasets/mot && cd ~/Datasets/mot
curl -LO https://motchallenge.net/data/MOT16.zip && unzip -q MOT16.zip -d MOT16
curl -LO https://motchallenge.net/data/MOT17Labels.zip && unzip -q MOT17Labels.zip -d MOT17Labels
```

Then, from the repository folder (`prepare` needs `ffmpeg`):

```bash
python3 scripts/mot_eval.py prepare MOT17-02
python3 scripts/mot_eval.py prepare MOT17-04
python3 scripts/mot_eval.py prepare MOT17-09
```

For MOT17-04, `prepare` makes `test-data/mot17-04/clip.mp4` and turns the labels into a track log in the app's format. On the board, make the folder with `mkdir -p test-data/mot17-04`. Copy the clip into it with `scp`, run it there (`./scripts/run_scenes.sh mot17-04`), bring `results/mot17-04/tracks.jsonl` back and score it:

```bash
python3 scripts/mot_eval.py eval mot17-04
```

![The street at night with the app's overlay, and beside it two columns, true and app: people in the zone now and line crossings so far, both updating as people walk through](images/mot17-street.gif)

Both logs go through the same scene rules, so the difference is the detector and the tracker alone. I drew the zones and lines on these same sequences, from what the frames and foot-point plots show rather than from the scores, so the results are not from unseen data (`results/mot17-geometry.log` has my first zones too).

![Two frames from MOT17-09, the shopfront, with the app's overlay. Left: one person walking right past the pavement line, outlined in a wider green box, tagged 1 found. Right: a group walking right close together across the same line; one is outlined green and the others pink, tagged found and missed](images/mot17-09-crossings.jpg)

Green outlines are crossings the app counted, pink the ones it missed. A person alone is easy. In a group, the people behind are half hidden, and two of the three crossings around that frame are lost.

**Gotcha:** video encoded from JPEG frames is full-range with no color tags, and the board's decoder refuses it ("not-negotiated"). `prepare` converts it to limited range and tags BT.709.

## Step 6: send the counts to a dashboard

Start a subscriber in a second shell on the board first, so it catches every message:

```bash
mosquitto_sub -h 127.0.0.1 -t 'people/#' -v
```

Then add `--mqtt` to the command from Step 3:

```bash
sudo docker exec qimsdk-people python3 /home/qimsdk/people/scripts/people_app.py \
  --scene /home/qimsdk/people/configs/gate.yaml \
  --input /home/qimsdk/people/test-data/gate/clip.mp4 \
  --output /home/qimsdk/people/results/gate/gate.mp4 --mqtt 127.0.0.1
```

Tracked boxes go out on `people/gate/tracks` for every frame, events on `people/gate/events`, and a status once a second of video on `people/gate/status`:

```json
{"scene": "gate", "camera": "CAM 04", "t": 0.07, "people": 8, "zones": {},
 "lines": {"gates": {"in": 0, "out": 0, "inside": 0}}}
```

My captures are in `results/mqtt/`. The broker listens only on the board itself by default; add a listener and authentication before a dashboard on another machine subscribes.

**Gotcha:** `qtimsgpub` has its own JSON option, but it drops each box's class label. The JSON from `qtimlmetaparser` keeps it, so the app publishes that.

## Step 7: many streams on the board

`scripts/streams.sh` starts several copies of the app at once, each decoding, detecting, tracking, drawing and encoding its own 1080p video, flat out:

```bash
sudo docker exec qimsdk-people bash -c "cd /home/qimsdk/people && scripts/streams.sh 10 door results/bench/s10 --split"
```

A stream that stays above 30 FPS while the others run could have been a live camera. These are files, not live cameras, with the CPU governor pinned to `performance`, and only the seconds when every stream was running count (`scripts/all_at_once.py`, `results/bench/README.md`):

| Streams | NPU cores | Overlay | Slowest stream |
|---|---|---|---|
| 1 | 1 | this app's | 144.3 FPS (median of 3 runs, start-up included) |
| 7 | 1 | this app's | 32.4 FPS |
| 10 | both | this app's | 30.7 FPS (30.8 FPS in a second run) |
| 11 | both | this app's | 26.9 FPS (28.6 FPS in a second run) |
| 12 | both | this app's | 25.6 FPS |
| 12 | both | IMSDK's | 32.8 FPS |

![A line chart of the slowest stream's FPS against streams at once, from 6 to 12. 1 NPU core: 37.8 at 6 and 32.4 at 7. Both NPU cores: 54.0 at 6 falling to 39.0 at 8, 34.2 at 9, 30.7 at 10, 26.9 at 11 and 25.6 at 12, crossing a dashed 30 FPS line between 10 and 11. Both cores with IMSDK's overlay: 32.8 at 12](images/streams.png)

By default every copy runs on the same NPU core, which shares out about 220 frames a second: on kernel 6.8.0-1093 seven copies fit, and an 8th fails to load the model. 6.8.0-1096 loads an 8th too, but then none of them holds 30 FPS. `--split` alternates between the two cores, and ten streams then run at 33 FPS on average. The slowest of the ten held 30.7 and 30.8 FPS in two runs on 6.8.0-1093, and between 27.0 and 31.4 FPS in five runs on 6.8.0-1096, two of them without pinning the governor.

After that the CPU runs out, and most of it goes on my overlay, drawn in Python: from about 4 ms a frame with one stream to 18 to 22 ms with twelve. With IMSDK's own plain overlay (`--overlay native`) twelve streams held 32.8 FPS. With thirteen, every stream stopped early.

**Gotcha:** measure while everything runs. I first divided each stream's frames by its own running time, and that put eleven streams above 30 FPS. The streams start and finish apart, so part of that time each had more of the board to itself.

**Gotcha:** start streams a second apart, as the script does. Eight or more started in the same instant sometimes failed to load the NPU delegate or to get decoder buffers.

## Step 8: go live with a webcam

With a USB webcam plugged in before the container started:

```bash
sudo docker exec -it qimsdk-people python3 /home/qimsdk/people/scripts/people_app.py \
  --scene /home/qimsdk/people/configs/door.yaml \
  --input camera --width 1920 --height 1080 --display
```

`--display` shows the view on the board's monitor; `--output /home/qimsdk/people/results/live/camera.mp4` records it instead. Stop either with Ctrl-C, which also closes the MP4 properly. With a Logitech MX Brio at 1080p, a 20-second recorded run made 26.1 FPS including start-up (governor not pinned; `results/live/`). Draw the zones and lines for your own camera view with Step 4 first.

## Results

![The busy station concourse with a zone on the open floor: the people the app finds have boxes and timers, and several people at the zone's far edge have none](images/concourse.gif)

On the concourse, the people it misses are small once the frame is shrunk to the model's 640 x 640 input, or half cut off by the frame bottom.

Hand counts against the app, on the stock clips (`results/<scene>/eval.csv`). I drew every zone and line on these same clips (Step 4), so the scores show that the geometry can be right, not how a new camera will do:

| Scene | Checked | Hand count | App | Result |
|---|---|---|---|---|
| Queue (front lanes) | 5 frames, 5 s apart | 0 to 3 per frame | 0 to 2 | 4 frames in the range, 1 frame short by 1 person |
| Waiting area (two near rows of seats) | 7 frames, 5 s apart | 3 to 4 per frame | 2 to 3 | 4 frames in the range, 3 frames short by 1 person |
| Store doors | the whole 20 s clip | 4 in, 1 out | 4 in, 1 out | exact |
| Departures hall | the whole 15 s clip | 5 or 6 in, 0 out | 5 in, 0 out | within the range |
| Station entrance | 30 s to 50 s | 2 to 5 in, 0 out | 3 in, 0 out | within the range, but see below |
| Station concourse (open floor) | 4 frames, 9 s apart | 8 to 15 per frame | 8 to 11 | 2 frames within 1 person, 2 frames short by 4 |
| Ferry gates | the whole 16 s clip | 3 in, 0 out | 2 in, 0 out | 1 right, 1 false, 2 missed |

- **The queue has no queue in it.** People walk straight through the front lanes, 2.6 seconds at the longest, so the wait it shows is a walk. I have not tested the rule on a real queue.
- **The station entrance passes because its range is wide.** People walk along the line as much as across it. I would not trust that count.
- **The ferry gates fail.** People stand right on the gate exits, where the line has to go.

Against MOT17's ground truth, every frame (`results/mot17-*/eval.csv`):

| Sequence | People in the zone, true vs app (mean) | Frames within 1 person | Crossings found | Extra crossings |
|---|---|---|---|---|
| MOT17-04, street at night from a first floor, 35 s | 3.62 vs 3.27 | 97% | 10 of 13 | 0 |
| MOT17-09, shopfront at eye level, 18 s | 1.69 vs 1.28 | 85% | 9 of 13 | 1 |
| MOT17-02, near half of a square, 20 s | 5.98 vs 4.76 | 62% | 9 of 11 | 1 |

Zone counts hold up on the street and the shopfront and run about a person low on the square. Lines do less well: the app found 28 of 37 true crossings and added 2 that did not happen. Most misses are people in groups who hide each other's feet, which is why a door wants a camera looking steeply down.

![A step chart over 35 seconds of how many people are in that zone, true from MOT17's labels in white and the app in orange. The two lines track each other; the app is within one person in 97 percent of frames, and never more than three people away](images/mot17-04-zone.png)

The street's zone, frame by frame. The app is never more than three people away.

| Throughput, IQ-9075, governor pinned | Measured |
|---|---|
| A 1080p stream alone, end to end with rules and overlay | 144.3 FPS |
| 1080p file streams that each hold 30 FPS, 1 NPU core | 7 |
| Ten 1080p file streams, both NPU cores | 33 FPS on average, the slowest stream 27.0 to 30.8 FPS |
| The same with IMSDK's native overlay | 12 (14 failed) |

## Two people through a door

![AI-generated clip of an office door seen from above and behind. A man walks through and a woman follows right behind him; the panel counts 1 in, then 2 in, and as she is counted the line at the sill turns red with a card that says Two through together](images/doorway.gif)

**This clip is AI-generated.** I had no real footage of this, so I staged the walk with plain figures in Blender and had a video model paint people and a room over them. The app ran on it as usual. It shows what the rule does, not how often it is right.

The whole rule is two settings on a counting line (`configs/doorway.yaml`):

```yaml
lines:
  - name: door
    label: Door
    a: [0.432, 0.666]    # door sill, foot of the left post
    b: [0.569, 0.631]    # door sill, foot of the right post
    in_dir: up
    tailgate_s: 1.5      # two people in within this time: an event
    tailgate_lane: 1.0   # anywhere along the line; lower for a row of gates
```

When the second person is counted in time, the app sends a `tailgate` event and the line turns red. It doesn't know whether that person was allowed in, so the card only says "Two through together".

**Gotcha:** set `tailgate_lane` to 1.0 across a single door. It is how far apart along the line the two may be, as a share of its length. The default, 0.15, is for a row of gates: here it counts both people but sends no alert (`results/doorway/lane.log`).

**The time between them is an estimate.** The event says the two came 1.0 s apart; in the staged walk, their feet reach the line in the picture 0.67 s apart (`results/doorway/staged-gap.log`). A crossing counts only once the feet are clearly past the line, and a foot planted just beyond the sill delays that until the next step. Set `tailgate_s` with room to spare.

## What this doesn't do (yet)

- **Wait times in the waiting area are unreliable.** People sitting close together swap IDs, so a stay breaks into pieces: 18 IDs entered the zone 42 times for 3 or 4 people who sat through all of it (`results/waiting-room/dwell.log`). The head count holds; the timer doesn't.

![Two close-ups of the waiting area, less than half a second apart. A seated person's timer reads 0:16 in the first and 0:00 in the second, though the person has not moved from the seat](images/timer-reset.jpg)

Same person, same seat: a new track ID restarts the timer.

- **A door you can trust needs its own camera.** The store count is exact only with the line on the pavement: across the threshold, the door frame hid people's feet, and a line there counts 2 in and 0 out, not 4 and 1 (`results/store-door/threshold-line.log`). Put the camera above the door, tilted steeply down.
- **Small people in a busy space are missed.** Lowering the detection threshold from 30 to 15 found no more (`results/concourse-c15/counts.log`). Detecting on tiles should help; I haven't tried it.
- **Counters and fitting rooms are scene files only.** No stock clip shows them in real time from a fixed camera, so nothing about them is measured. The fitting-room file assumes a corridor camera outside the booths, never inside.
- **Dense crowds.** People hide each other, and a density model suits a packed platform better.
- **Who, or why.** The app counts and times. It doesn't identify anyone or judge intent.
- **Qualcomm's own analytics services.** Qualcomm publishes People and Region Analytics microservices as containers, documented for Qualcomm Linux. I didn't use them: these rules are Python you can read and change.

## Project structure

```
dragonwing-people-analytics/
├── configs/                 a YAML file per scene
├── scripts/
│   ├── people_app.py        the app: the IMSDK pipeline, file or camera in, MP4 or screen out
│   ├── scene.py             the engine: zones, lines, timers and events from a scene file
│   ├── analytics.py         zone, line and dwell-timer building blocks
│   ├── hud.py               the overlay
│   ├── imsdk_meta.py        reads and writes IMSDK's detection records
│   ├── footprints.py        where people walk, for drawing a scene
│   ├── replay.py            re-runs a scene on a recorded track log
│   ├── evaluate.py          hand-count frames, and the app against the hand counts
│   ├── mot_eval.py          MOT17 clips and ground truth, and the app against them
│   ├── geometry_compare.py  MOT17 scores for an older scene file and the current file
│   ├── pace.py              checks a clip is real time, not sped up
│   ├── clip_facts.sh        clip lengths and sizes, and the MOT archives', for this guide
│   ├── box_heights.py       how tall people are in each scene, as a fraction of the frame
│   ├── render_hero.py       the walls at the top: each camera's track log replayed on its clip, tiled
│   ├── explain.py           the pipeline clip, MOT17 frames and the charts in this guide
│   ├── reel.py              the scene clips, and MOT17 with the true count beside the app's
│   ├── walkthrough.py       the counting-line clip, a step at a time
│   ├── shapes.py            the picture sizes the clips are rendered in
│   ├── render_diagram.sh    the how-it-works diagram (needs my studio brand folder)
│   ├── brand_v4.py          my brand's drawing for the pictures (needs my studio brand folder)
│   ├── brand_photos.py      the cover photos for the brand's cover renderer (same)
│   ├── render_media.sh      makes every picture and video in this guide (same)
│   ├── wall_run.sh          four scenes at once, for the clip at the top
│   ├── run_scenes.sh        every scene on its clip
│   ├── streams.sh           many copies of the app at once
│   ├── all_at_once.py       each stream's FPS while all of them run
│   ├── start_container.sh   starts the IMSDK container for this project
│   ├── board_facts.sh       the image size and IMSDK defaults this guide quotes
│   └── tests/               the rules on synthetic tracks, no board needed
├── test-data/               where each clip comes from, and the hand counts
├── results/                 the board runs behind this guide's numbers
├── images/                  the pictures in this guide; images/src/ draws the diagram
├── verify                   tests, re-scored evaluations and the README check
└── assets/fonts/            the overlay's font
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `frames=0` and "not-linked" in the log | The clip isn't H.264. Convert it (command 1 below) |
| "not-negotiated" before the first frame, on a limited-range clip | The decoder refuses its color tags, such as an sRGB transfer with no matrix. Rewrite the tags without re-encoding (command 2) |
| "not-negotiated" on a full-range clip | Encoded from JPEG frames, with no color tags. Convert to limited range and tag it BT.709 (command 3) |
| Counts flicker around a zone's edge | The edge runs through where people stand. Move it into empty floor (Step 4) |
| A line misses people you can see crossing | The line is where people are too small to track. Move it to where `footprints.py` shows dense dots |
| An extra stream fails with "Failed to modify graph with delegate!" and "Failed to create engine!" | That NPU core is full. Use `--split`, or `--npu-core` per stream |
| Streams fail with "Cannot allocate memory" or "Failed to create element" for `v4l2h264dec` | Killed runs can leave the video driver's sessions open until none are left. Reboot the board. Let a run on a file finish by itself: Ctrl-C doesn't stop it cleanly. Stop a webcam run (Step 8) with Ctrl-C |
| The pipeline stops after a frame or two, with no error | An exception in a Python callback. Look for a `Traceback` above the summary line |
| No webcam found | It was plugged in after the container started. Run `./scripts/start_container.sh` again |

```bash
# 1. convert to H.264
ffmpeg -i in.mp4 -an -c:v libx264 -pix_fmt yuv420p out.mp4
# 2. rewrite the color tags, no re-encoding
ffmpeg -i in.mp4 -c copy \
  -bsf:v h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1 \
  -color_primaries bt709 -color_trc bt709 -colorspace bt709 out.mp4
# 3. full range to limited range, tagged BT.709
ffmpeg -i in.mp4 -an -vf scale=out_range=tv:out_color_matrix=bt709,format=yuv420p \
  -c:v libx264 -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 out.mp4
```

## Going further

- **Film your own door** from above, check the geometry with Step 4 and the count with Step 5.
- **Draw the overlay on the GPU.** Past ten streams the Python overlay is the limit; drawing zones and timers with IMSDK's overlay elements would free the CPU for more streams.
- **A dashboard.** Subscribe to `people/+/status` and plot every camera's counts in one place.

## Credits

- Stock footage from Pexels and Pixabay under their free licenses; every clip's page and author is in `test-data/SOURCES.md`, except the author of the departures hall clip (https://www.pexels.com/video/28101563/), whose name I didn't note
- The doorway clip (`images/doorway.gif`, and the doorway scene in the video) is AI-generated: my own Blender layout, painted by the video model HappyWan (Alibaba) through Runway
- YOLOX (Megvii, Apache-2.0), in Qualcomm's w8a8 build from the IMSDK samples
- MOT17 and MOT16 (Milan, Leal-Taixé, Reid, Roth and Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831), CC BY-NC-SA 3.0, https://motchallenge.net/data/MOT17/. The pictures made from it (`images/mot17-*`) are under the same license
- Montserrat by Julieta Ulanovsky and contributors, SIL Open Font License 1.1 (`assets/fonts/OFL.txt`)

## License

The code is Apache-2.0, see `LICENSE`. The MOT17 pictures (`images/mot17-*`) keep MOT17's CC BY-NC-SA 3.0 license (Credits).
