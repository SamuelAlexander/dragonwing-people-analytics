#!/bin/bash
# The README's how-it-works diagram (images/how-it-works.png, 1600 x 1200, also the Hackster
# one) and its phone variant (images/how-it-works-phone.png, 1080 x 1350), from
# images/src/how-it-works*.html: the brand's grounds, a headless Chrome shot of each page, then
# the corner mark. The photos (images/src/cam_*.jpg, wall_thumb.jpg) are made locally and not
# committed: clean frames of the stock clips, and images/src/wall.jpg made small
# (scripts/render_media.sh covers).
set -euo pipefail
cd "$(dirname "$0")/.."
STUDIO=${STUDIO:-$HOME/Projects/studio}
NODE=${NODE:-/opt/homebrew/bin/node}
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" "$STUDIO/brand/tools/render.py" media/brand.json --only ground
"$NODE" "$STUDIO/brand/tools/shoot.mjs" images/src/shots.json
"$PY" "$STUDIO/brand/tools/render.py" media/brand.json --only images/how-it-works.png images/how-it-works-phone.png
