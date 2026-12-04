# 五重塔の庭 — Japanese Pagoda Garden

A fully **procedurally generated** semi-realistic Japanese garden: a five-story pagoda,
koi pond, arched bridge, torii gate, stone lanterns, zen garden and autumn flora —
generated from scratch by a Blender Python script, then shipped as a **standalone,
serverless Three.js experience** in a single `index.html`.

Everything you see (terrain, pagoda, trees, rocks, water, textures) is built by code —
no downloaded models, no hand-modeled assets, no image files.

---

## Deliverables

| File | Description |
|---|---|
| `index.html` | Complete offline browser experience (28 MB, everything inlined). **Double-click to open — no web server needed.** |
| `garden.blend` | Full editable Blender 5.3 project (all 36 generators' output, materials, lights, cameras) |
| `garden.glb` | Exported interactive asset (19.5 MB, glTF 2.0 + clearcoat / emissive-strength / specular extensions) |
| `generate_garden.py` | The complete, reproducible Blender generation script (native `bpy`/`bmesh` only) |
| `preview.png` | 1920×1080 Cycles hero render (Metal GPU, 160 samples, denoised) |
| `preview_{front,pond,walk,aerial}.png` | Secondary Cycles previews from four cameras |
| `README.md` | This file |
| `parts/` | Modular sources (`p0_core`…`p4_main`) concatenated into `generate_garden.py` |
| `app.js`, `build_html.py`, `scene_meta.json` | Viewer source, offline-bundler, scene metadata |
| `textures/` | Procedurally generated PNG texture sets (albedo/rough/normal per material) |
| `js/libs/three/` | Vendored three.js r180 (MIT) used by the bundler |

Scene stats: **36 objects · ~192,000 triangles · ~214,000 vertices · 26 PBR materials ·
72 procedural textures**. Blender build time: ~9 s. Full pipeline (build → render → export): under 3 minutes on Apple M4 Max.

---

## Opening the viewer

Just open `index.html` in any recent desktop browser (Chrome, Edge, Safari, Firefox):

```bash
open index.html        # macOS
```

The GLB, three.js, OrbitControls, GLTFLoader and all textures are inlined (base64 /
verbatim source), so the page works from `file://` with zero network access.
A lantern-themed loading screen shows real decode/parse progress.

**Requirements:** WebGL2-capable GPU browser. Works on integrated GPUs; tested
headless on SwiftShader as well.

---

## Controls

| Action | Input |
|---|---|
| Orbit | Left-drag |
| Zoom | Mouse wheel / pinch |
| Pan | Right-drag (or two-finger drag) |
| **Walk (first-person)** | Click **♟ Walk** button or press `V` |
| — move while walking | `W A S D` / arrow keys, `Shift` to run, drag to look |
| **Day / Night toggle** | ☾ Night button or `N` |
| Reset view | ⟲ button or `R` |
| Fullscreen | ⛶ button or `F` |

Animated in-engine: pond ripples (vertex-displaced water shader), waterfall flow,
circling koi with tail sway, drifting sakura petals (380 instanced, wind-blown,
respawned at the tree line), lantern glow with flame flicker, smooth 1-second
day↔night crossfade (sun/hemi/ambient intensities, fog, sky gradient dome,
point lights in every stone lantern, exposure).

---

## Reproducing from scratch

```bash
# 1. Generate the whole scene, save .blend, render previews, export .glb
/Applications/Blender.app/Contents/MacOS/Blender -b -P generate_garden.py -- --stage all

# stages: save | render | export | all   (--quick = low-sample test renders)

# 2. (Re)build the single-file viewer (inlines three.js r180 + garden.glb + app.js)
python3 build_html.py
```

`generate_garden.py` is the concatenation of `parts/p0_core.py` … `parts/p4_main.py`
(kept modular for development; edit a part, then re-concatenate — see build line above).

The generator is deterministic (seeded RNG) and writes textures into `textures/`,
metadata into `scene_meta.json`, and packs everything into `garden.blend`.

---

## What's in the garden

* **Five-story pagoda** (`(0, 16)`) — stone stepped foundation, vermilion columns with
  entasis, tokō-bracket clusters, lattice shōji windows, plaster walls, door,
  balustraded verandas, five sweeping *irimoya*-style roofs built from polar-surface
  shells with corner upturn, eave-end tile discs (*nokidōke*), gold hip ridges and
  sōrin finial with nine rings, flame-pearl and phoenix-gold cap.
* **Koi pond** — organic star-convex shoreline (two harmonic lobes), dredged basin,
  dark reflective water, moss-rimmed shoreline stones, 16 lily pads, 5 koi
  (kohaku / ōgon varieties) that patrol the pond in the viewer, stone waterfall
  spilling from the northern rockfall into the pond.
* **Verdant island & arched bridge** — moon-bridge (*taikōbashi*) with handrails over
  the pond's eastern bay.
* **Torii gate** — vermilion myōjin-style with curved two-layer kasagi, gakuzuka,
  nuki, stone-base rings, at the southern approach.
* **Stone lanterns** — 12 *tōrō* with fire-boxes (emissive at night + point lights in viewer).
* **Zen garden** — raked sand rectangle (rippled bump field) with stone group and border kerbs.
* **Flora** — 14 cherry trees, 8 Japanese maples, layered pine trees with cloud pads,
  6 bamboo groves, reeds, ferns, grass tufts, ground petals, distant conifer belt
  on the surrounding hills.
* **Terrain** — 257×257 displaced noise hills enclosing the garden, with flattened
  pads under the pagoda / paths / zen garden, a winding stone-paved approach with
  stepping stones, and moss/dirt splash patches.
* **Light** — late-afternoon sun (warm, low), Nishita sky with autumn dust,
  volumetric scatter, ACES-tonemapped Cycles render.

---

## Technical notes

### Coordinate convention
Blender world `(x, y, z-up)`; exported glTF is Y-up. The viewer maps
`three(x, y, z) = (bx, bz, −by)`. Pond, koi paths and petal fields are driven by
`scene_meta.json` so the JS animation matches the Blender geometry exactly.

### Procedural PBR textures
Every material (26) gets a 512² albedo/roughness pair + derived normal map,
generated with NumPy (value-noise fbm, domain warp, tile motifs for roof tiles,
granite speckle, bark grain, water caustics, sand ripples…) and written as PNG via
a custom writer — **zero external assets**. The exporter bakes them into the GLB.

### Blender 5.3 notes
- `BMFace.smooth` (was `use_smooth`), `bmesh.ops.transform` for translation.
- Sky texture: `SINGLE_SCATTERING`, `AEROSOL_DENSITY` property names.
- Cycles GPU: `preferences.add_device('METAL')` path.
- Bucket consolidation: thousands of generated fragments are merged into one mesh
  per material at build time to keep object/draw-call count low (36 objects total).

### Viewer implementation
- three.js r180 `WebGLRenderer` — PCF soft shadows (2048 map), ACES tone mapping,
  PMREM room-environment IBL, gradient sky dome with crossfade for night blend,
  distance fog matching time of day.
- Water: `onBeforeCompile` shader injection (traveling sine waves) + drifting
  normal map; waterfall texture UV scroll; koi animated along pond-contour-aware
  elliptical paths with heading and tail sway; petals are a `DynamicDrawUsage`
  `InstancedMesh` with per-instance tumble.
- First-person mode raycasts the terrain mesh for ground following; camera stays
  above water, clamped to garden bounds.
- Single-file build: each ES module (three core/module, loaders, controls) is
  wrapped into an IIFE whose exports are destructured into the shared scope —
  no bundler dependency, no `node_modules` at runtime.

---

## Troubleshooting

- **Black screen / no WebGL2** — the page shows a notice; enable hardware
  acceleration or try another browser.
- **Slow first frame** — SwiftShader/older GPUs compile 26 material variants; the
  loader waits for `renderer.compile()` so the first visible frame is hitch-free.
- **Want smaller payload?** Re-run stage `export` with lower-res textures
  (`make_pbr(..., 256)` in `parts/p0_core.py:build_all_materials`) — halves the file.

---

## Licenses

three.js r180 — MIT (vendored, inlined verbatim). All generated geometry,
textures and code — yours to use.
