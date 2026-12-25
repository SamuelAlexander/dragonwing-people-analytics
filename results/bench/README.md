# Throughput, 2026-12-25: measured only while every stream runs (IQ-9075, governor pinned to performance, reset after)

The figures in the guide. The runs below divide each stream's frames by its own running time.
Streams start a second apart and finish apart, so that average includes seconds when a stream had
more of the board to itself, and it reads high. Now `people_app.py --fps-log` writes each stream's
frame count once a second, and `scripts/all_at_once.py` counts only the seconds when every stream
ran. By that measure **ten streams hold 30 FPS or more, not eleven**.

Same board, image, model, clip and script as below. Raw logs: `results/bench-2026-12-25/<run>/`
and `<run>.txt`; the last two columns below are `all_min_fps` and `min_fps` in `../bench_log.csv`.

| Run | Streams | NPU cores | Overlay | All running for | Slowest while all run | Slowest over its own run |
|---|---|---|---|---|---|---|
| `s6` | 6 | default | ours | 35.5 s | 37.8 FPS | 41.2 FPS |
| `s7` | 7 | default | ours | 35.9 s | 32.4 FPS | 36.4 FPS |
| `s6_split` | 6 | both | ours | 22.5 s | 54.0 FPS | 56.7 FPS |
| `s8_split` | 8 | both | ours | 26.7 s | 39.0 FPS | 43.5 FPS |
| `s9_split` | 9 | both | ours | 27.5 s | 34.2 FPS | 38.5 FPS |
| `s10_split` | 10 | both | ours | 32.3 s | 30.7 FPS | 34.7 FPS |
| `s10_split_b` | 10 | both | ours | 33.1 s | 30.8 FPS | 34.8 FPS |
| `s11_split` | 11 | both | ours | 34.0 s | 26.9 FPS | 31.5 FPS |
| `s11_split_b` | 11 | both | ours | 31.5 s | 28.6 FPS | 32.3 FPS |
| `s12_split` | 12 | both | ours | 32.2 s | 25.6 FPS | 29.7 FPS |
| `s12_split_native` | 12 | both | IMSDK's | 26.0 s | 32.8 FPS | 36.5 FPS |

A stream alone, start-up included: 144.3 / 143.7 / 144.3 FPS. The overlay takes 3.8 to 3.9 ms a frame
with one stream and 17.6 to 21.7 ms with twelve. Thirteen streams were not run again.

# Throughput, 2026-12-15: the current overlay (IQ-9075, governor pinned to performance, reset after)

The same board, image, model, clip and script as the 2026-12-09 runs below, re-run because
`scripts/hud.py` changed (brand v4: thinner boxes, tags kept off the people). Raw logs are in
`results/bench-2026-12-15/<run>/run_<n>.log` and `<run>.txt`; the governor check is
`results/bench-2026-12-15/governor.txt`. Every multi-stream run started its streams 1 s apart
(`scripts/streams.sh`), `s6` and `s6_split` included (on 2026-12-09 those two started at once).
IMSDK's own overlay was not re-run: it doesn't use `hud.py`.

| Run | Streams | NPU cores | Overlay | Slowest stream | All streams finished in |
|---|---|---|---|---|---|
| one stream, 3 runs | 1 | default | ours (hud.py) | 146.5 / 146.7 / 145.3 FPS | 15.2 to 15.3 s |
| `s6` | 6 | default | ours | 41.4 FPS | 56.3 s |
| `s7` | 7 | default | ours | 36.1 FPS | 64.6 s |
| `s8` | 8 | default | ours | 8th stream fails to start (same delegate error) | 64.9 s |
| `s6_split` | 6 | both | ours | 56.4 FPS | 43.2 s |
| `s9_split` | 9 | both | ours | 38.0 FPS | 63.1 s |
| `s10_split` | 10 | both | ours | 34.3 FPS | 69.6 s |
| `s11_split` | 11 | both | ours | 31.7 FPS | 75.7 s |
| `s12_split` | 12 | both | ours | 28.7 FPS | 83.2 s |
| `s13_split` | 13 | both | ours | every stream stopped early (0 to 1,154 of 2,067 frames), decoder warning "eos sent too early" | 23.8 s |

What changed against 2026-12-09:

- **The overlay costs less.** One stream: 3.8 ms a frame (was 6.3), 146.5 FPS end to end (was
  106.6). With 12 streams: 16.2 to 22.4 ms (was 20 to 27).
- **One NPU core is still the first limit**: about 220 frames a second shared (`s6`, `s7`),
  and an 8th stream on it still fails to load the delegate.
- **Both cores: 11 streams now hold 30 FPS or more** (was 10); 12 hold 28.7.
- **13 streams (7 on one core) don't run**, like 14 with IMSDK's overlay before. 12 is still
  the most the board ran.

The 2026-12-09 runs below used the earlier overlay; they stay as the record.

# Throughput, 2026-12-09 (IQ-9075, Ubuntu 24.04, governor pinned to performance, reset after)

Image: `qimsdk-python:latest`, `sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e`,
built 2026-10-16. Model: Qualcomm's sample `yolox_quantized.tflite` (w8a8) on the QNN
delegate (HTP), delegate performance mode left at its default. Input: the door scene's
clip, 1920x1080, 23.976 FPS, 2,067 frames, decoded from the file as fast as the pipeline
runs. Every stream does everything the app does: decode, NPU detection, tracking, the scene
rules in Python, the overlay, and H.264 encode to its own MP4.

"FPS" is each stream's frames divided by its own wall-clock time, start-up included
(`people_app.py` prints it). A stream that holds 30 FPS or more while the others run could
have been a live 30 FPS camera.

| Run | Streams | NPU cores | Overlay | Slowest stream | All streams finished in |
|---|---|---|---|---|---|
| one stream, 3 runs | 1 | default | ours (hud.py) | 106.3 / 106.6 / 107.6 FPS | 20.5 to 20.7 s |
| `s6` | 6 | default | ours | 36.3 FPS | 58.3 s |
| `s7` | 7 | default | ours | 35.1 FPS | 66.6 s |
| `s8` | 8 | default | ours | 8th stream fails to start | 67.1 s |
| `s6_split` | 6 | both | ours | 49.5 FPS | 43.1 s |
| `s9_split` | 9 | both | ours | 36.3 FPS | 66.3 s |
| `s10_split` | 10 | both | ours | 32.2 FPS | 72.8 s |
| `s11_split` | 11 | both | ours | 29.4 FPS | 80.2 s |
| `s12_split` | 12 | both | ours | 26.4 FPS | 88.0 s |
| `s12_split_native` | 12 | both | IMSDK's `qtivoverlay` | 36.5 FPS | 66.3 s |
| `s14_split_native` | 14 | both | IMSDK's `qtivoverlay` | 7 streams stopped within 10 s (0 to 359 frames), 7 hung (killed after 8 min) | |

What this shows:

- **One NPU core is the first limit.** With every stream on the delegate's default core the
  streams share about 218 frames a second (6 x 36.3), the same ceiling the
  unattended-luggage guide measured with a different clip.
- **An 8th stream on one core fails to load the NPU delegate** ("Failed to modify graph
  with delegate!", then "Failed to create engine!"), in 2 runs of 2. With `--split` each
  core carries at most 6 here, and 12 streams start.
- **Both cores lift the ceiling.** `--npu-core 0/1` alternates streams between the two
  cores (`htp_device_id` in the delegate options): 10 streams hold 30 FPS or more each.
- **Then the CPU is the limit, and our overlay is most of it.** With 12 streams the
  overlay's per-frame time rose from about 6 ms (one stream) to 20 to 27 ms; with IMSDK's
  native overlay instead of the Python layer, 12 streams held 36.5 FPS or more.
- **14 is too many** (7 per core): the board did not run them. 12 is the most measured.

Start-up: `s6` and `s6_split` started all streams at once. The other multi-stream runs
start them 1 s apart (`scripts/streams.sh`), because 8 or more started in the same instant
sometimes failed to load the delegate or to allocate decoder buffers ("buffer size 3133440
is smaller then negotiated size 7077888"). With a gap, a stream's first and last seconds
overlap fewer others, so the slowest-stream figures are slightly kind; `s6` (no gap)
against `s7` (gap) shows the size of it.

Raw logs: `<run>/run_<n>.log` and `<run>.txt`; the summary table is `../bench_log.csv`.
Each run is `scripts/streams.sh <N> door results/bench/<run> [--split] [--overlay native]`
inside the container, with the governor pinned before and reset after on the host:
`echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`.

## Disk, 2026-12-09

| What | Size | Command |
|---|---|---|
| The QIM SDK 2.1 image, `qimsdk-python:latest` | 3.99 GB | `docker image ls` on the board |
| The seven scene clips in use (`test-data/*/clip.mp4`, counter withdrawn) | 221 MB | `scripts/clip_facts.sh` (`results/clip_facts.log`) |
