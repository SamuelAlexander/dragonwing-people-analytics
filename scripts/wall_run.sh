#!/bin/bash
# Run several scenes at the same time on the board, each writing its annotated MP4 and its
# track log to results/wall/<run>/, for scripts/render_hero.py. Streams start a second
# apart. Four streams on the default NPU core: the configuration behind every wall.
#
# Usage (on the board, from the project folder): ./scripts/wall_run.sh <run> scene [scene ...]
#
set -euo pipefail
NAME=${NAME:-qimsdk-people}
DOCKER=(docker); docker info >/dev/null 2>&1 || DOCKER=(sudo docker)
cd "$(dirname "$0")/.."
RUN=${1:?run name}; shift
OUT=results/wall/$RUN
mkdir -p "$OUT"
i=0
for s in "$@"; do
  echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" > "$OUT/$s.log"
  "${DOCKER[@]}" exec "$NAME" python3 /home/qimsdk/people/scripts/people_app.py \
    --scene "/home/qimsdk/people/configs/$s.yaml" \
    --input "/home/qimsdk/people/test-data/$s/clip.mp4" \
    --output "/home/qimsdk/people/$OUT/$s.mp4" \
    --log "/home/qimsdk/people/$OUT/${s}_tracks.jsonl" --no-snapshots \
    >> "$OUT/$s.log" 2>&1 &
  i=$((i + 1))
  sleep 1
done
wait
for s in "$@"; do echo "$s: $(grep -h 'frames=' "$OUT/$s.log")"; done
