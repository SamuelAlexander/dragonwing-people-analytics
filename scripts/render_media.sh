#!/usr/bin/env bash
# Every README image, GIF and video of this guide in Sam's brand v4, from the board's track
# logs and the source clips (nothing needs the board). Run from the repo root on the Mac
# that has the studio folder (scripts/brand_v4.py imports ~/Projects/studio/brand):
#
#   scripts/render_media.sh            # everything, about an hour
#   scripts/render_media.sh stills     # one group: stills, pipeline, walls, explainer, reels, walkthrough, covers
#
# Heavy steps run one at a time under nice, x264 on 4 threads (X264_THREADS=8 for more). For a long run, wrap it:
#   offload --local --name media -- scripts/render_media.sh walls
# render.py runs with the project venv here: the cover photo (scripts/brand_photos.py) loads
# the scene files, which need PyYAML.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
run() { echo "== $*"; nice -n 10 "$PY" "$@"; }
want() { [ $# -eq 0 ] || [[ " $ARGS " == *" $1 "* ]]; }
ARGS="$*"

if [ -z "$ARGS" ] || want stills; then
  run scripts/explain.py streams --out images/streams.png
  run scripts/explain.py timeline --seq mot17-04 --out images/mot17-04-zone.png
  run scripts/explain.py crossings --seq mot17-09 --frames 81 236 --out images/mot17-09-crossings.jpg
  run scripts/footprints.py results/gate/tracks.jsonl --video test-data/gate/clip.mp4 \
      --scene configs/gate.yaml --out images/footprints-gate.jpg --size 1280x720
  run scripts/explain.py clips --out images/clips.jpg
  run scripts/explain.py reset --out images/timer-reset.jpg
  run scripts/render_hero.py still --run A --at 7.9 --out images/src/wall.jpg
  run scripts/replay.py results/waiting-room/tracks.jsonl --scene configs/waiting-room.yaml \
      --video test-data/waiting-room/clip.mp4 --still 19 --out images/waiting-zone.jpg --quiet --brand --size 1280x720
fi
if [ -z "$ARGS" ] || want covers; then
  "$PY" -c "from PIL import Image; Image.open('images/src/wall.jpg').resize((512, 384), Image.LANCZOS).save('images/src/wall_thumb.jpg', quality=90)"
  scripts/render_diagram.sh                     # how-it-works.png and its phone variant
  "$PY" ~/Projects/studio/brand/tools/render.py media/brand.json
fi
if [ -z "$ARGS" ] || want pipeline; then
  run scripts/explain.py pipeline --scene store-door --start 10.8 --end 19.6 \
      --out media/pipeline.mp4 --gif images/pipeline.gif --gif-width 720 --gif-fps 8
fi
if [ -z "$ARGS" ] || want walls; then
  run scripts/render_hero.py wall --run A --scenes queue,waiting-room,store-door,terminal \
      --out media/wall_a.mp4 --shapes 4x5,9x16
  run scripts/render_hero.py wall --run B --scenes queue,door,concourse,store-door \
      --out media/wall_b.mp4 --shapes 4x5,9x16
  run scripts/render_hero.py wall --run C --scenes concourse,waiting-room,door,terminal \
      --out media/wall_c.mp4 --shapes 4x5,9x16
  for w in a b c; do
    run scripts/explain.py gif media/wall_$w.mp4 --out media/wall_$w.gif --width 800 --fps 10 --seconds 8 --colors 200
  done
  cp media/wall_a.gif images/hero.gif
  run scripts/explain.py gif media/wall_b.mp4 --out images/wall-b.gif --width 640 --fps 8 --seconds 8 --colors 200
fi
if [ -z "$ARGS" ] || want explainer; then
  run scripts/render_hero.py explainer --run A --out media/explainer.mp4
fi
if [ -z "$ARGS" ] || want reels; then
  run scripts/reel.py film --out media/scenes                              # the scenes film, for posts
  run scripts/reel.py mot17-film --out media/mot17
  run scripts/reel.py stock --out media/readme_scenes --shapes 4x3         # the README's GIFs come from these two
  run scripts/reel.py mot17 --out media/readme_mot17 --shapes 4x3
  cut() { run scripts/explain.py gif "$1" --out "images/$2.gif" --width 720 --fps "$3" --start "$4" --seconds "$5" --colors "${6:-128}"; }
  cut media/readme_scenes_4x3.mp4 queue 10 0.1 5.8          # each scene's seconds in the reel
  cut media/readme_scenes_4x3.mp4 waiting-alert 10 6.1 5.5
  cut media/readme_scenes_4x3.mp4 store-door 10 12.1 5.8
  cut media/readme_scenes_4x3.mp4 doorway 10 24.6 4.4 255   # AI-generated: the README says so beside it
  cut media/readme_scenes_4x3.mp4 concourse 10 35.2 5.8
  cut media/readme_mot17_4x3.mp4 mot17-street 8 0.1 8
fi
if [ -z "$ARGS" ] || want walkthrough; then
  run scripts/walkthrough.py --out media/walkthrough
  run scripts/explain.py gif media/walkthrough_4x3.mp4 --out images/crossing.gif --width 640 --fps 10 --start 13.6 --seconds 4.3
  ffmpeg -v error -y -ss 20.2 -i media/walkthrough_16x9.mp4 -frames:v 1 -vf scale=1280:-1 -q:v 3 images/event.jpg
fi
echo "render_media: done"
