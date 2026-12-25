#!/bin/bash
# N copies of the app at once, flat out, each with its own MP4: how many cameras can one
# board keep up with? Run inside the container, from /home/qimsdk/people.
#
#   scripts/streams.sh <N> <scene> <out folder> [--split] [extra people_app.py flags]
#
# --split alternates the streams between the two NPU cores (--npu-core 0/1).
# Streams start one second apart: eight started in the same instant sometimes fail to
# load the NPU delegate or to allocate decoder buffers (a start-up race, not a limit).
# Prints each stream's summary line (its average over its own run), the total, and each
# stream's FPS while all N ran (scripts/all_at_once.py). A stream that stays above 30 FPS
# while all N run could have been a live 30 FPS camera.
set -u
N=${1:?streams}; SCENE=${2:?scene}; OUT=${3:?output folder}; shift 3
SPLIT=0; [ "${1:-}" = "--split" ] && { SPLIT=1; shift; }
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
start=$(date +%s.%N)
for i in $(seq 1 "$N"); do
  core=(); [ $SPLIT = 1 ] && core=(--npu-core $(( (i - 1) % 2 )))
  python3 scripts/people_app.py --scene "configs/$SCENE.yaml" \
    --input "test-data/$SCENE/clip.mp4" --output "/tmp/stream_$i.mp4" \
    --no-snapshots --fps-log "$OUT/fps_$i.csv" "${core[@]+"${core[@]}"}" "$@" > "$OUT/run_$i.log" 2>&1 &
  sleep "${GAP:-1}"
done
wait
end=$(date +%s.%N)
for i in $(seq 1 "$N"); do echo "stream $i: $(grep -E '^frames=' "$OUT/run_$i.log")"; done
python3 -c "import sys; print(f'all {sys.argv[3]} done in {float(sys.argv[2]) - float(sys.argv[1]):.1f} s')" "$start" "$end" "$N"
python3 scripts/all_at_once.py "$OUT" "$N"
