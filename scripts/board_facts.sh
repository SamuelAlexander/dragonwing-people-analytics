#!/bin/bash
# Board facts the README quotes, written to results/board_facts.log: the container image's
# size and qtimlpostprocess's default number of results. Run on the board from the project
# folder, with the container started (scripts/start_container.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-qimsdk-people}
DOCKER=(docker); docker info >/dev/null 2>&1 || DOCKER=(sudo docker)
{
  echo "# scripts/board_facts.sh, $(date +%F)"
  "${DOCKER[@]}" image ls --format 'image {{.Repository}}:{{.Tag}} size={{.Size}}' | grep qimsdk-python
  echo "sample models: $(du -sh ~/Downloads/qimsdk_samples | cut -f1)"
  echo "gst-inspect-1.0 qtimlpostprocess, property results:"
  "${DOCKER[@]}" exec "$NAME" gst-inspect-1.0 qtimlpostprocess | grep -A3 '^ *results '
} > results/board_facts.log
cat results/board_facts.log
