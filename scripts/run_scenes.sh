#!/bin/bash
# Run every scene (or the ones named) on its clip, inside the container, and keep the
# outputs the evaluation and the README use: the annotated MP4, the events, and the raw
# track log for replay.py / evaluate.py.
#
# Usage (on the board, from the project folder): ./scripts/run_scenes.sh [scene ...]
# Each scene's clip is test-data/<scene>/clip.mp4. EXTRA="--mqtt 127.0.0.1" adds flags.
set -euo pipefail
NAME=${NAME:-qimsdk-people}
DOCKER=(docker); docker info >/dev/null 2>&1 || DOCKER=(sudo docker)
cd "$(dirname "$0")/.."
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=($(ls configs | sed -n 's/\.yaml$//p'))
for s in "${scenes[@]}"; do
  [ -f "test-data/$s/clip.mp4" ] || { echo "skip $s: no test-data/$s/clip.mp4"; continue; }
  mkdir -p "results/$s"
  echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" > "results/$s/run.log"
  # The container writes as root: clear the last run's events from inside it.
  "${DOCKER[@]}" exec "$NAME" rm -rf "/home/qimsdk/people/results/$s/events"
  "${DOCKER[@]}" exec "$NAME" python3 /home/qimsdk/people/scripts/people_app.py \
    --scene "/home/qimsdk/people/configs/$s.yaml" \
    --input "/home/qimsdk/people/test-data/$s/clip.mp4" \
    --output "/home/qimsdk/people/results/$s/$s.mp4" \
    --events "/home/qimsdk/people/results/$s/events" \
    --log "/home/qimsdk/people/results/$s/tracks.jsonl" ${EXTRA:-} \
    2>&1 | tee -a "results/$s/run.log" | grep -E "frames=|Error|Traceback" || true
done
