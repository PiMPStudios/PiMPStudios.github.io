#!/usr/bin/env python3
"""Build a fully offline, single-file index.html:
inlines three.js (core+module), required addons, app.js and the garden GLB (base64).
Run:  python3 build_html.py
"""
import base64, json, re, sys, os

ROOT = os.path.dirname(os.path.abspath(__file__))
THREE = os.path.join(ROOT, "js", "libs", "three")

RE_IMPORT = re.compile(r"^import\s*(?:\{[\s\S]*?\}|\*\s+as\s+\w+|\w+)\s*from\s*['\"][^'\"]+['\"];?\s*\n", re.M)
RE_EXPORT = re.compile(r"^export\s*(?:default\s+)?\{([^}]*)\}(?:\s*from\s*['\"][^'\"]+['\"])?\s*;?\s*\n?", re.M)


def wrap_chunk(src: str, name: str, seen=None) -> str:
    """Convert an ES module into an IIFE that returns its exports,
    destructured into the shared module scope."""
    src = RE_IMPORT.sub("", src)
    exported = []

    def _exp(m):
        inner = m.group(1)
        if " as " in inner or m.group(0).count("from"):
            pass
        for part in inner.split(","):
            part = part.strip()
            if not part:
                continue
            if " as " in part:
                local, alias = [p.strip() for p in part.split(" as ")]
                exported.append((local, alias))
            else:
                exported.append((part, part))
        return ""

    src = RE_EXPORT.sub(_exp, src)
    for i, line in enumerate(src.splitlines()):
        s = line.strip()
        if (s.startswith("import ") or s.startswith("export ")) and not s.startswith("//"):
            raise RuntimeError(f"{name}: leftover module syntax line {i}: {s[:90]}")
    if not exported:
        return f"(() => {{\n{src}\n}})();\n"
    if seen is not None:
        fresh = [(l, a) for l, a in exported if a not in seen]
        seen.update(a for _, a in exported)
        exported = fresh
    ret = ", ".join(loc if loc == al else f"{loc}: {al}" for loc, al in exported)
    decl = ", ".join(al for _, al in exported)
    if not exported:
        return f"(() => {{\n{src}\n}})();\n"
    return f"const {{ {decl} }} = (() => {{\n{src}\nreturn {{ {ret} }};\n}})();\n"


def read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def main():
    parts = []
    parts.append("/* ===== three.js r180 (inlined, MIT) ===== */\n")
    seen = set()
    parts.append(wrap_chunk(read(os.path.join(THREE, "build", "three.core.js")), "three.core.js", seen))
    parts.append(wrap_chunk(read(os.path.join(THREE, "build", "three.module.js")), "three.module.js", seen))
    for rel in ("examples/jsm/utils/BufferGeometryUtils.js",
                "examples/jsm/environments/RoomEnvironment.js",
                "examples/jsm/loaders/GLTFLoader.js",
                "examples/jsm/controls/OrbitControls.js"):
        parts.append(f"\n/* ===== {os.path.basename(rel)} ===== */\n")
        parts.append(wrap_chunk(read(os.path.join(THREE, rel)), rel, seen))

    app = read(os.path.join(ROOT, "app.js"))
    meta = read(os.path.join(ROOT, "scene_meta.json")).strip()
    app = app.replace("__META__", meta)

    glb_path = os.path.join(ROOT, "garden.glb")
    with open(glb_path, "rb") as f:
        glb_b64 = base64.b64encode(f.read()).decode("ascii")
    print(f"GLB: {os.path.getsize(glb_path)/1e6:.1f} MB -> base64 {len(glb_b64)/1e6:.1f} MB")
    app = app.replace("__GLB_B64__", glb_b64)

    script = "\n".join(parts) + "\n\n/* ===== garden app ===== */\n'use strict';\n" + \
        app.replace("'use strict';", "")

    html_head = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>Japanese Pagoda Garden — 五重塔の庭</title>
<style>
  :root { color-scheme: dark; }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: #0a0c10; font-family: 'Segoe UI', 'Hiragino Sans', system-ui, sans-serif; }
  #view { position: fixed; inset: 0; display: block; }
  #title { position: fixed; top: 16px; left: 20px; color: #f5e9da; text-shadow: 0 2px 10px rgba(0,0,0,.6); pointer-events: none; user-select: none; z-index: 5; }
  #title h1 { font-size: 19px; font-weight: 600; letter-spacing: .12em; }
  #title p  { font-size: 11px; opacity: .75; letter-spacing: .28em; margin-top: 2px; }
  #ui { position: fixed; top: 14px; right: 14px; display: flex; flex-direction: column; gap: 8px; z-index: 10; }
  #ui button {
    background: rgba(18,16,20,.55); color: #f2e8dc; border: 1px solid rgba(255,235,210,.22);
    border-radius: 9px; padding: 8px 14px; font-size: 13px; letter-spacing: .04em; cursor: pointer;
    backdrop-filter: blur(8px); transition: background .2s, border-color .2s; text-align: left; min-width: 118px;
  }
  #ui button:hover { background: rgba(120,60,50,.45); border-color: rgba(255,205,160,.55); }
  #ui button.active { background: rgba(170,60,45,.55); border-color: rgba(255,190,140,.8); }
  #hint { position: fixed; left: 20px; bottom: 18px; color: #e8dcc8; font-size: 12px; opacity: 0;
          transition: opacity .8s; text-shadow: 0 1px 6px #000; pointer-events: none; z-index: 5; letter-spacing: .05em; }
  #keys { position: fixed; right: 16px; bottom: 14px; color: rgba(240,228,210,.55); font-size: 10.5px; z-index: 5;
          text-align: right; line-height: 1.7; pointer-events: none; text-shadow: 0 1px 4px #000; letter-spacing: .04em; }
  #overlay { position: fixed; inset: 0; background: radial-gradient(ellipse at 50% 38%, #1d1416 0%, #0b0a0d 72%);
             display: flex; flex-direction: column; align-items: center; justify-content: center; z-index: 50; transition: opacity .7s; }
  #overlay.fade { opacity: 0; }
  #overlay .lantern { font-size: 46px; animation: glow 2.4s ease-in-out infinite; }
  @keyframes glow { 0%,100% { filter: drop-shadow(0 0 6px #ff9a3c); opacity: .85 } 50% { filter: drop-shadow(0 0 22px #ffb45c); opacity: 1 } }
  #overlay h2 { color: #e9d9c4; font-weight: 500; letter-spacing: .35em; margin: 14px 0 4px; font-size: 16px; }
  #overlay .jp { color: rgba(233,217,196,.55); letter-spacing: .6em; font-size: 11px; margin-bottom: 26px; }
  #barwrap { width: min(320px, 70vw); height: 3px; background: rgba(255,255,255,.12); border-radius: 2px; overflow: hidden; }
  #bar { height: 100%; width: 0%; background: linear-gradient(90deg, #b8442e, #e8a34e); transition: width .15s; }
  #pct { color: rgba(233,217,196,.5); font-size: 10px; margin-top: 8px; letter-spacing: .2em; }
  #err { position: fixed; inset: 0; display: none; align-items: center; justify-content: center; color: #f0d8c0;
         background: #120d10; z-index: 99; font-size: 14px; text-align: center; line-height: 1.8; padding: 30px; }
</style>
</head>
<body>
<canvas id="view"></canvas>
<div id="title"><h1>PAGODA GARDEN</h1><p>五重塔の庭 · AUTUMN EVENING</p></div>
<div id="ui">
  <button id="b-day">☾ Night</button>
  <button id="b-walk">♟ Walk</button>
  <button id="b-reset">⟲ Reset</button>
  <button id="b-full">⛶ Fullscreen</button>
</div>
<div id="hint">W A S D to walk · drag to look · shift to run · V exits walk mode</div>
<div id="keys">drag orbit · wheel zoom · right-drag pan<br>V walk · N night · R reset · F fullscreen</div>
<div id="overlay">
  <div class="lantern">🏮</div>
  <h2>CULTIVATING THE GARDEN</h2>
  <div class="jp">庭の手入れ中</div>
  <div id="barwrap"><div id="bar"></div></div>
  <div id="pct">0%</div>
</div>
<div id="err">This viewer needs WebGL 2.<br>Please open index.html in a recent browser with hardware acceleration enabled.</div>
<script type="module">
"""
    html_tail = """
</script>
<script>
window.addEventListener('error', (e) => {
  if (!window.__garden_ok && e.message && /WebGL|getContext|three|module/i.test(e.message + ' ' + (e.error||''))) {
    document.getElementById('err').style.display = 'flex';
  }
});
setTimeout(() => { const o = document.getElementById('overlay');
  if (o && o.style.display !== 'none' && !window.__garden_ok) o.querySelector('h2').textContent = 'STILL GROWING THE GARDEN…'; }, 15000);
</script>
</body>
</html>
"""
    out = os.path.join(ROOT, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html_head + script + html_tail)
    print(f"index.html: {os.path.getsize(out)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
