#!/usr/bin/env python3
"""build_web.py -- inline the three.js bundle, garden GLB and metadata into one
standalone index.html that works from file:// with no external requests."""
import base64
import json
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)


def read(path):
    with open(path, "rb") as f:
        return f.read()


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<meta name="theme-color" content="#101312">
<title>Pagoda Garden — 五重塔の庭</title>
<meta name="description" content="A procedurally built Japanese pagoda garden, rendered in real time with three.js.">
<style>
:root {
  --ink: #101312;
  --cream: #f3e9d7;
  --muted: rgba(243, 233, 215, 0.55);
  --line: rgba(243, 233, 215, 0.20);
  --vermilion: #b23a25;
  --gold: #d8b06b;
  --glass: rgba(14, 18, 17, 0.42);
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; width: 100%; height: 100%;
  background: #0c0f0e; color: var(--cream);
  font-family: "Hiragino Mincho ProN", "Yu Mincho", "Songti SC", "Iowan Old Style", "Times New Roman", serif;
  overflow: hidden; -webkit-font-smoothing: antialiased;
  overscroll-behavior: none;
}
#scene {
  position: fixed; inset: 0; width: 100%; height: 100%;
  display: block; touch-action: none; cursor: grab;
  background: #879aa6;
}
#scene:active { cursor: grabbing; }
.vignette {
  position: fixed; inset: 0; pointer-events: none; z-index: 2;
  background:
    radial-gradient(ellipse at 50% 45%, rgba(0,0,0,0) 42%, rgba(0,0,0,0.16) 74%, rgba(0,0,0,0.46) 100%);
  mix-blend-mode: multiply;
}
.brand {
  position: fixed; z-index: 5; top: 26px; left: 28px;
  display: flex; align-items: flex-start; gap: 13px;
  pointer-events: none; user-select: none;
}
.seal {
  width: 38px; height: 38px; display: grid; place-items: center;
  background: var(--vermilion); color: #f7e9d7;
  font-size: 21px; line-height: 1; border-radius: 2px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.35), inset 0 0 0 1px rgba(255,255,255,0.16);
  transform: rotate(-1.5deg);
}
.brand h1 {
  margin: 2px 0 2px; font-size: 13px; letter-spacing: 0.34em;
  font-weight: 600; text-transform: uppercase; color: #f5ecdd;
  text-shadow: 0 1px 6px rgba(0,0,0,0.45);
}
.brand p {
  margin: 0; font-size: 11px; letter-spacing: 0.28em;
  color: var(--muted); font-weight: 400;
}
.tools {
  position: fixed; z-index: 6; top: 26px; right: 28px;
  display: flex; gap: 8px; align-items: center;
}
.tool {
  width: 38px; height: 38px; border-radius: 50%;
  display: grid; place-items: center; position: relative;
  background: var(--glass); color: var(--cream);
  border: 1px solid var(--line);
  -webkit-backdrop-filter: blur(9px); backdrop-filter: blur(9px);
  cursor: pointer; transition: background .25s, border-color .25s, transform .2s;
  padding: 0; font: inherit;
}
.tool:hover { background: rgba(35, 42, 38, 0.66); border-color: rgba(243,233,215,0.42); }
.tool:active { transform: scale(0.94); }
.tool svg { width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 1.4; }
.tool .day-ic { display: block; }
.tool .night-ic { display: none; }
body.night .tool .day-ic { display: none; }
body.night .tool .night-ic { display: block; }
body.night .tool { background: rgba(23, 18, 13, 0.55); border-color: rgba(216, 176, 107, 0.30); }
.tool.on { color: var(--gold); }
#btn-walk {
  position: fixed; z-index: 6; right: 28px; bottom: 25px;
  display: flex; align-items: center; gap: 9px;
  padding: 9px 17px 8px 15px; border-radius: 24px;
  background: var(--glass); border: 1px solid var(--line);
  color: var(--cream); cursor: pointer;
  -webkit-backdrop-filter: blur(9px); backdrop-filter: blur(9px);
  font-family: inherit; transition: background .25s, border-color .25s;
}
#btn-walk:hover { background: rgba(35, 42, 38, 0.66); border-color: rgba(243,233,215,0.42); }
#btn-walk span { font-size: 10px; letter-spacing: 0.24em; text-transform: uppercase; }
#btn-walk em { font-style: normal; font-size: 10px; color: var(--muted); letter-spacing: 0.08em; }
#btn-walk svg { width: 14px; height: 14px; stroke: currentColor; fill: none; stroke-width: 1.5; }
body.walk #btn-walk { border-color: rgba(216,176,107,0.55); color: var(--gold); }
.hint {
  position: fixed; z-index: 5; left: 29px; bottom: 27px;
  font-size: 9.5px; letter-spacing: 0.19em; text-transform: uppercase;
  color: var(--muted); pointer-events: none; user-select: none;
  transition: opacity 1.5s; text-shadow: 0 1px 4px rgba(0,0,0,0.6);
}
.hint.quiet { opacity: 0.28; }
.crosshair {
  position: fixed; z-index: 4; left: 50%; top: 50%; width: 22px; height: 22px;
  transform: translate(-50%, -50%); pointer-events: none; opacity: 0;
  transition: opacity .3s;
}
.crosshair:before, .crosshair:after {
  content: ""; position: absolute; background: rgba(243,233,215,0.65);
}
.crosshair:before { left: 50%; top: 0; width: 1px; height: 100%; transform: translateX(-0.5px); }
.crosshair:after { top: 50%; left: 0; height: 1px; width: 100%; transform: translateY(-0.5px); }
body.walk .crosshair { opacity: 0.45; }
.help {
  position: fixed; z-index: 20; left: 50%; top: 50%; transform: translate(-50%, -50%) translateY(12px);
  width: min(430px, calc(100vw - 48px));
  background: rgba(12, 16, 15, 0.88);
  border: 1px solid rgba(243,233,215,0.22); border-radius: 3px;
  -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px);
  padding: 28px 30px 26px; opacity: 0; pointer-events: none;
  transition: opacity .3s, transform .3s;
  box-shadow: 0 24px 80px rgba(0,0,0,0.5);
}
.help.open { opacity: 1; transform: translate(-50%, -50%) translateY(0); pointer-events: auto; }
.help h2 { margin: 0 0 4px; font-size: 13px; letter-spacing: 0.28em; text-transform: uppercase; font-weight: 500; }
.help .jp { color: var(--muted); font-size: 11px; letter-spacing: 0.18em; margin-bottom: 22px; }
.help dl { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 18px; margin: 0; }
.help dt { font-size: 10px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--gold); }
.help dd { margin: 0; font-size: 12px; color: var(--muted); }
.help .close {
  position: absolute; right: 15px; top: 13px; width: 28px; height: 28px;
  border: 0; background: transparent; color: var(--muted); cursor: pointer; font-size: 18px;
}
.help .close:hover { color: var(--cream); }
#loading {
  position: fixed; z-index: 50; inset: 0;
  display: grid; place-items: center;
  background:
    radial-gradient(ellipse at 50% 38%, #1a2320 0%, #0c0f0e 68%, #080a09 100%);
  transition: opacity .9s ease;
}
#loading.done { opacity: 0; pointer-events: none; }
.load-inner { width: min(360px, 74vw); text-align: center; transform: translateY(-2vh); }
.load-seal {
  width: 58px; height: 58px; display: grid; place-items: center; margin: 0 auto 24px;
  border: 1px solid rgba(216,176,107,0.55); color: var(--gold);
  font-size: 30px; line-height: 1; border-radius: 50%;
}
#loading h2 {
  margin: 0 0 9px; font-size: 13px; font-weight: 500;
  letter-spacing: 0.38em; color: #f2e7d6; text-transform: uppercase;
}
#loadTitle { margin: 0 0 26px; font-size: 10px; letter-spacing: 0.22em; color: var(--muted); text-transform: uppercase; }
.load-bar { height: 1px; background: rgba(243,233,215,0.17); overflow: hidden; }
#loadBar { display: block; height: 1px; width: 0%; background: var(--gold); transition: width .16s linear; }
#loadPct { margin: 11px 0 0; font-size: 9px; letter-spacing: 0.24em; color: rgba(243,233,215,0.44); }
#loading.error #loadPct { color: #e7a08c; letter-spacing: 0.08em; text-transform: none; font-size: 11px; }
.credit {
  position: fixed; z-index: 5; bottom: 28px; left: 50%; transform: translateX(-50%);
  font-size: 8px; letter-spacing: 0.28em; color: rgba(243,233,215,0.24);
  text-transform: uppercase; pointer-events: none; user-select: none;
}
@media (max-width: 760px) {
  .brand { top: 18px; left: 18px; gap: 10px; }
  .seal { width: 32px; height: 32px; font-size: 18px; }
  .brand h1 { font-size: 10px; letter-spacing: 0.26em; }
  .brand p { font-size: 9px; letter-spacing: 0.2em; }
  .tools { top: 18px; right: 18px; gap: 6px; }
  .tool { width: 33px; height: 33px; }
  .tool svg { width: 14px; height: 14px; }
  .hint { display: none; }
  #btn-walk { right: 18px; bottom: 18px; padding: 8px 14px; }
  .credit { display: none; }
  .help { padding: 24px 22px; }
  .help dl { grid-template-columns: 1fr; }
}
@media (max-height: 500px) {
  .hint, .credit { display: none; }
}
</style>
</head>
<body>
<canvas id="scene" aria-label="Interactive 3D Japanese pagoda garden"></canvas>
<div class="vignette"></div>

<header class="brand">
  <div class="seal">庭</div>
  <div>
    <h1>Pagoda Garden</h1>
    <p>五重塔 · 山水庭</p>
  </div>
</header>

<nav class="tools" aria-label="Viewer controls">
  <button class="tool" id="btn-night" title="Day / night (N)" aria-label="Day or night lighting">
    <svg class="day-ic" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4.1"/><path d="M12 2.6v2.1M12 19.3v2.1M2.6 12h2.1M19.3 12h2.1M5.4 5.4l1.5 1.5M17.1 17.1l1.5 1.5M18.6 5.4l-1.5 1.5M6.9 17.1l-1.5 1.5"/></svg>
    <svg class="night-ic" viewBox="0 0 24 24"><path d="M19.5 14.8A8.1 8.1 0 0 1 9.2 4.5 8.4 8.4 0 1 0 19.5 14.8Z"/></svg>
  </button>
  <button class="tool" id="btn-reset" title="Reset camera (R)" aria-label="Reset camera">
    <svg viewBox="0 0 24 24"><path d="M4.5 8.2A8.4 8.4 0 1 1 4 14.1"/><path d="M4.6 4.5v4.2h4.2"/></svg>
  </button>
  <button class="tool" id="btn-full" title="Fullscreen (F)" aria-label="Fullscreen">
    <svg viewBox="0 0 24 24"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>
  </button>
  <button class="tool" id="btn-help" title="Controls (H)" aria-label="Help">
    <svg viewBox="0 0 24 24"><path d="M9.3 9a2.8 2.8 0 1 1 4.3 2.4c-.9.5-1.6 1-1.6 2.2"/><circle cx="12" cy="17.6" r="0.7" fill="currentColor" stroke="none"/></svg>
  </button>
</nav>

<div class="hint">Drag to orbit &nbsp;·&nbsp; Scroll to zoom &nbsp;·&nbsp; Right-drag to pan</div>
<div class="credit">Procedurally grown in Blender · Real-time WebGL</div>

<button id="btn-walk" aria-label="Toggle walking mode">
  <svg viewBox="0 0 24 24"><path d="M13.2 5.1a1.7 1.7 0 1 0 .1 0M11 9.2 8.6 13l-2.2 6.7M14.4 8.4l2.5 3.3 2.6 2.1M14.9 11.7l-1.2 3.5-3.5 4.6"/></svg>
  <span>Walk</span><em>庭を歩く</em>
</button>

<div class="crosshair"></div>

<div class="help" id="help" role="dialog" aria-label="Controls">
  <button class="close" id="help-close" aria-label="Close">×</button>
  <h2>Wander the garden</h2>
  <div class="jp">操作 · Controls</div>
  <dl>
    <dt>Orbit</dt><dd>Drag</dd>
    <dt>Zoom</dt><dd>Scroll / pinch</dd>
    <dt>Pan</dt><dd>Right-drag</dd>
    <dt>Walk</dt><dd>W · drag to look</dd>
    <dt>Night</dt><dd>N</dd>
    <dt>Reset</dt><dd>R</dd>
    <dt>Fullscreen</dt><dd>F</dd>
    <dt>Close</dt><dd>Esc</dd>
  </dl>
</div>

<div id="loading">
  <div class="load-inner">
    <div class="load-seal">庭</div>
    <h2>Pagoda Garden</h2>
    <p id="loadTitle">Growing the five-storey pagoda</p>
    <div class="load-bar"><span id="loadBar"></span></div>
    <p id="loadPct">0%</p>
  </div>
</div>

<script type="text/plain" id="glbData">__GLB_BASE64__</script>
<script>window.GARDEN_META = __META_JSON__;</script>
<script>__BUNDLE__</script>
</body>
</html>
"""


def main():
    bundle = read(os.path.join(BASE, "bundle.js")).decode("utf-8")
    glb_path = os.path.join(ROOT, "garden.glb")
    glb = read(glb_path)
    meta_path = os.path.join(BASE, "meta.json")
    meta = json.loads(read(meta_path))
    glb_b64 = base64.b64encode(glb).decode("ascii")
    html = HTML
    html = html.replace("__GLB_BASE64__", glb_b64)
    html = html.replace("__META_JSON__", json.dumps(meta, separators=(",", ":")))
    html = html.replace("__BUNDLE__", bundle)
    out = os.path.join(ROOT, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[web] index.html {os.path.getsize(out) / 1e6:.2f} MB "
          f"(glb {len(glb)/1e6:.2f} MB, bundle {len(bundle)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
