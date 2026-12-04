# Japanese Pagoda Garden — Interactive 3D

A semi-realistic Japanese temple garden built **procedurally** with Blender's Python API and
viewed in the browser with **Three.js** — fully offline, single file.

![preview](preview.png)

## Quick start (viewer)

Double-click **`index.html`** (or open it in any modern browser via `file://`).
That's it — the Three.js libraries and the entire 38 MB 3D scene are embedded in the file.
No server, no network, no install.

### Viewer controls

| Action | Orbit mode | Walk mode |
| --- | --- | --- |
| Look / move | left-drag orbits · scroll zooms · right-drag pans | mouse look (pointer lock) · `WASD` / arrows move · `Shift` run |
| Toggle mode | **Walk** button (click, then click the canvas to capture the mouse) | **Orbit** button or `Esc` |
| Reset view | **Reset view** button | same |
| Day / night | **🌙 Night** / **☀ Day** button (night lights the stone-lantern flames) | same |
| Fullscreen | **⛶ Fullscreen** button | same |

Live effects: rippling pond water, six koi swimming (with wagging tails), drifting
cherry-blossom petals, and glowing lantern flames at night.

## What's in the scene

- **Five-story pagoda** (~14 m): octagonal-plan stories, squircle-curved roofs with
  individually placed **kawara roof tiles** (6,000+), hip caps, eave cap rows, gold corner
  discs, latticed (kōshi) window walls, stair core, verandas, and a golden *sōrin* finial.
- **Koi pond** with a raked **zen gravel garden** (concentric ripple rings + placed
  mossy stones), a **stone waterfall** with foam, lily pads, and **six painted koi**.
- **Arched stone bridge** crossing the pond, a stone **tea house (tsubo)**,
  **stone lanterns** (toro) with emissive flames, a vermilion **torii** gateway,
  low post-and-rail fences, and a stepping-stone path.
- **Vegetation**: blossom cherry (sakura) and maple trees with lumpy organic canopies,
  pines, two **bamboo groves** (segmented stems + leaf clumps), ferns, grass tufts,
  mossy boulders, and a bed of fallen petals.
- **Environment**: rolling hills, a warm late-afternoon sun with soft shadows,
  and a Hosek–Wilkie sky.

Everything is smooth organic/architectural geometry — no voxels, no boxes.

## File listing

| File | Size | What it is |
| --- | --- | --- |
| `index.html` | ~49 MB | **The viewer.** Three.js r147 (core, GLTFLoader, OrbitControls, PointerLockControls) + the whole GLB embedded as base64. Open it directly. |
| `garden.glb` | ~38 MB | The scene as a glTF binary (Y-up, baked PBR textures, animated-ready koi/water). |
| `garden.blend` | ~9 MB | Native Blender 5.3 file — full procedural materials (unbaked), lights, sky, hero camera. |
| `generate_garden.py` | — | The procedural generator. Rebuilds the entire scene deterministically in ~3 s. |
| `preview.png` | ~1.5 MB | 1600×900 Cycles hero render (128 samples, denoised, Metal GPU). |
| `work/export_glb.py` | — | Bakes the procedural PBR node materials to image textures and exports `garden.glb`. |
| `work/build_html.py` | — | Assembles `index.html` from `work/index_template.html` + local Three.js + the GLB. |
| `work/index_template.html` | — | Viewer source (UI + app logic, with build-time placeholders). |

## Regenerating everything

Blender 5.3 (headless) on macOS with a Metal GPU:

```bash
# 1) rebuild the scene + save garden.blend + stats
blender --background --python generate_garden.py

# 2) (optional) high-quality hero render -> preview.png
blender --background --python work/preview.py

# 3) bake procedural materials + export garden.glb (~2.5 min)
blender --background --python work/export_glb.py

# 4) rebuild the offline viewer
python3 work/build_html.py
```

The generator is seeded (`SEED` in `generate_garden.py`) — every rebuild is
byte-identical in layout, so edits are reproducible.

## Technical notes

- **Geometry**: ~63 mesh objects, ~374 k vertices / ~303 k faces, all generated with
  bmesh (no imported meshes). Roofs use a squircle-super-elliptic curve profile
  (`|x/a|^2.6 + |y/a|^2.6 = 1` style) so the eaves sweep up at the corners like real
  Japanese roofs; tiles are instanced as individual curved shells along that profile.
- **Materials**: ~30 PBR materials built from node graphs (noise/voronoi/brick/marble
  mixing, vertex-color-driven variation, sRGB-corrected procedural patterns). For the
  GLB, `work/export_glb.py` bakes each procedural material to a 1024–2048 px diffuse
  texture (Cycles, object-space UVs) and flattens the rest to constant PBR values,
  since glTF can't carry node graphs.
- **Viewer**: Three.js r147 UMD, ACES tone mapping, sRGB output, PCF soft shadows,
  a warm key sun matched to the Blender lighting, hemisphere + fill light, fog.
  Koi paths, water ripple, and petals are animated on the CPU each frame; night mode
  swaps the sun for moonlight and turns up the lantern emissive + point lights.
- **Blender 5.3 quirks handled**: HOSEK_WILKIE sky (no Nishita), TexCoord "Object"
  output index 3, Mix-node socket indices, matrix row/column conventions, stale
  `nodes.new()` proxies on bake (re-fetch via `nodes[name]` for active/selected).

## Requirements

- Viewer: any modern browser (Chrome/Firefox/Safari/Edge) with WebGL. ~50 MB of RAM
  while the embedded GLB decodes; a GPU is recommended but software fallback works.
- Rebuilding: Blender 5.3 (`brew install blender` on macOS) — Cycles Metal GPU is
  auto-detected; CPU fallback works.
