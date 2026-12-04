#!/bin/bash
# Double-click this in Finder to open the garden in your browser.
#
# Browsers refuse to fetch a .glb from file://, so the viewer needs to be
# served over http. This starts a one-line server and opens the page; close
# this Terminal window (or press Ctrl-C) when you are done.
cd "$(dirname "$0")" || exit 1
PORT=8765
URL="http://localhost:$PORT/index.html"

if ! lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  python3 -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null || true' EXIT
  sleep 1
fi

open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null
echo "Pagoda Garden is at $URL"
echo "Press Ctrl-C (or close this window) to stop serving."
wait
