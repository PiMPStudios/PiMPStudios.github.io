#!/bin/bash
# Headless-Chrome screenshot of the browser viewer, for terminal-only checks.
#
#   ./build/webshot.sh /tmp/web.png 1440 810
#   Q="night=1&cam=zen" ./build/webshot.sh /tmp/zen.png
#
# VTB is the virtual-time budget in ms; give it room to fetch and decode the
# GLB. The query string understands shot=1 (skip the loading fade), night=1,
# cam=<preset>, walk=1.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$DIR")"
OUT="${1:-/tmp/web.png}"
W="${2:-1600}"
H="${3:-900}"
Q="${Q:-}"
# tolerate "night=1" or "?night=1"
[ -n "$Q" ] && [ "${Q:0:1}" != "?" ] && Q="?$Q"
PORT="${PORT:-8765}"
VTB="${VTB:-90000}"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

(cd "$ROOT" && python3 -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1) &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
sleep 1

"$CHROME" --headless=new \
  --use-gl=angle --use-angle=metal \
  --window-size="$W,$H" --hide-scrollbars \
  --virtual-time-budget="$VTB" \
  --enable-logging=stderr \
  --screenshot="$OUT" "http://127.0.0.1:$PORT/index.html$Q" 2>&1 \
  | grep -iE "console|uncaught" \
  | grep -viE "gpu|display_link|dbus|vulkan|deprecat" | head -20 || true
ls -la "$OUT"
