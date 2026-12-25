#!/bin/bash
# Lengths and sizes of the test clips and the MOT archives the README quotes, written to
# results/clip_facts.log. Usage: ./scripts/clip_facts.sh [path to the MOT folder]
set -euo pipefail
cd "$(dirname "$0")/.."
MOT=${1:-$HOME/Datasets/mot}
FFPROBE=$(command -v /opt/homebrew/bin/ffprobe || command -v ffprobe)
{
  echo "# scripts/clip_facts.sh, $(date +%F)"
  for f in test-data/*/clip.mp4; do
    s=$(basename "$(dirname "$f")")
    d=$("$FFPROBE" -v error -show_entries format=duration -of csv=p=0 "$f")
    n=$("$FFPROBE" -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate -of csv=p=0 "$f")
    printf 'clip %s duration=%.1fs frames_rate=%s bytes=%s\n' "$s" "$d" "$n" "$(stat -L -f %z "$f")"
  done
  shown="concourse door gate queue store-door terminal waiting-room"
  total=0; for s in $shown; do total=$((total + $(stat -L -f %z "test-data/$s/clip.mp4"))); done
  echo "clips shown ($shown): total_bytes=$total total_MB=$(echo "scale=1; $total / 1000000" | bc)"
  for z in MOT16.zip MOT17Labels.zip; do
    [ -f "$MOT/$z" ] && echo "archive $z bytes=$(stat -f %z "$MOT/$z") GB=$(echo "scale=3; $(stat -f %z "$MOT/$z") / 1000000000" | bc) MB=$(echo "scale=1; $(stat -f %z "$MOT/$z") / 1000000" | bc)"
  done
} > results/clip_facts.log
cat results/clip_facts.log
