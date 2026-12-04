# Pagoda Garden

A five-storey Japanese pagoda and its garden — terrain, koi pond, cascade,
footbridge, torii, zen garden, cherry blossoms, maples, pines, bamboo, stone
lanterns and 869k triangles of geometry — generated from scratch by a Python
script and shipped as an editable Blender file plus an interactive browser
viewer.

Nothing in the scene is an imported asset. Every mesh is built from code, every
texture is procedural and baked to PNG, every material is a glTF-friendly
Principled BSDF.

```
blender --background --python generate_garden.py      # ~90 s, everything
```

## Deliverables

| File | What it is |
| --- | --- |
| `generate_garden.py` | Master generation script (Blender 5.x, `bpy`) |
| `gen/` | The generator's modules (see layout below) |
| `garden.blend` | Complete editable scene: 36 objects, 44 materials, 7 cameras |
| `garden.glb` | Meshopt-compressed export, 37 MB, textures embedded |
| `garden_meta.json` | Camera presets, lantern positions, water line, koi orbits |
| `index.html` | Standalone Three.js viewer (no build step, no CDN) |
| `start.command` | Double-click to serve and open the viewer |
| `viewer.bundle.js` | Three.js + viewer, bundled to one classic script (671 KB) |
| `preview.png` | 1920×1080 Cycles render from the hero camera |
| `renders/` | The other composed views: approach, zen, water, glade, aerial, plus `browser_day.png` and `browser_night.png` from the WebGL viewer |
| `tex/` | Cached procedural textures (base colour / normal / ORM per material) |
| `build/` | Viewer source, bundler, and the inspection tools described below |

## Opening it in a browser

**Double-click `start.command`.** It starts a one-line server and opens the
page. That is the whole install.

```
python3 -m http.server 8765     # the same thing, by hand
```

Double-clicking `index.html` instead gets you most of the way: the JavaScript is
a plain (non-module) bundle, so it runs from `file://`, but browsers refuse to
fetch a `.glb` off the filesystem — Chrome blocks it as a cross-origin request.
The page notices and offers a file picker; choose `garden.glb` and the garden
loads identically, camera and koi and all. Lantern positions, camera presets and
the water line come from `garden_meta.json` when it can be fetched, and from
built-in presets when it cannot.

### Controls

| Input | Action |
| --- | --- |
| drag | orbit |
| scroll | zoom (in walk mode: rise / sink) |
| right-drag | pan |
| `1`–`7` | jump to a composed view (hero, approach, zen, water, glade, master, aerial) |
| `V` | first-person mode, then `WASD`, drag to look, `Shift` to run, `Q`/`E` to sink/rise |
| `N` | nightfall — lanterns light, moonlight, denser haze |
| `R` / `F` / `H` | reset view · fullscreen · help panel |

URL parameters, mostly for automated checks: `?cam=zen`, `?night=1`, `?walk=1`,
`?shot=1` (skip the loading fade so a screenshot never lands mid-transition).

What animates in the browser, and where it comes from:

- **Water** — `M_Water` / `M_StreamWater` normal maps scroll and their strength
  breathes, so the pond and stream shimmer without any vertex work.
- **Koi** — each `Koi_nn` is its own object carrying a `userData.orbit`
  (`px, py, rx, ry, a0, speed, depth, wobble, phase`) written by the generator.
  The viewer swims them along their authored ellipses and yaws them into the
  tangent, with a little body wag.
- **Petals** — `PetalDrift` is animated per vertex: each card falls, sways and
  drifts downwind, then wraps back to the canopy.
- **Lanterns** — positions come from `garden_meta.json`; after dark the
  `M_Glow` fireboxes brighten and a point light is switched on inside each one.

## Re-generating

```
blender --background --python generate_garden.py              # full quality
blender --background --python generate_garden.py -- --fast    # half density, EEVEE
blender --background --python generate_garden.py -- \
    --width 3200 --height 1800 --samples 256                  # big still
blender --background --python generate_garden.py -- --no-render
```

Useful flags: `--density 0.6`, `--seed 7`, `--engine BLENDER_EEVEE`,
`--force-textures` (ignore the `tex/` cache).

The viewer bundle is rebuilt with:

```
cd build && node build_viewer.mjs
```

## How the generator works

`generate_garden.py` composes the site in order — each stage prints its timing
and running triangle count:

1. **textures** — `gen/textures.py` bakes PBR sets (base colour, height→normal,
   roughness/metallic/AO packed as ORM, alpha sprites) into `tex/` with a stamp
   file so re-runs are instant.
2. **materials** — `gen/materials.py` wires those into 44 glTF-safe Principled
   materials. Anything fancier (vertex-colour tinting for weathering, world-space
   mapping) is done with nodes the exporter understands.
3. **layout** — `gen/layout.py` is the single source of truth for the plan:
   pagoda, pond, zen garden, torii, bridge, paths, stream hydrology, cameras.
   Terrain height is baked to a 30 cm raster that everything else samples, so a
   lantern, a tree and a stepping stone all agree on where the ground is.
4. **terrain** — sculpted ground with painted vertex colours (moss, dry dirt,
   shore sand, underwater mud, rock on steep slopes), a raked zen garden with
   concentric rings around its stones, stepping-stone paths, and layered distant
   ridges with deliberate view corridors.
5. **pagoda** — ~325k triangles: battered stone plinth, five storeys of
   vermilion columns, plaster walls, lattice windows, veranda railings, and
   roofs built from one parametric curved-roof surface so every storey, rafter
   row, round tile, `oni-gawara` ridge cap and the gilded *sōrin* share the same
   geometry math.
6. **water** — pond surface following the designed outline, stream ribbon riding
   the elevation curve, a stepped rock cascade with white-water sheets, shore
   rocks and pebble beach, an isle with a pine, koi, lily pads, reeds.
7. **structures** — torii, stone lanterns (three styles), arched footbridge,
   bamboo fences, tsukubai, viewing platform, plus vertex-colour weathering.
8. **planting** — trees are recursive curved branch tubes plus alpha foliage
   cards; species configs drive sakura, maple and pine; bamboo, shrubs, grass,
   ferns, reeds and lilies follow. Placement is scored: moisture, slope,
   proximity to water and paths, plus hard rules described below.
9. **world / light / camera** — Hosek-ish sky, low warm sun, cool sky fill,
   ground bounce, bounded scattering volume for haze, seven cameras.

### Composition is a constraint, not a hope

The garden plants itself *around* the photographs. `FrameBudget` in
`generate_garden.py` casts a fan of rays from every review camera to sampled
points on the pagoda and on the pond surface. A plant may only be placed if the
canopy sphere it would add (including its trunk column) leaves enough of those
rays free — 88% of the pagoda, 70% of the water. Ground cover is charged too,
because grass in front of a pond reads as a green lid over it. Everything else
is free to fill in, so the edges of the site go dense and wild while the vistas
stay clear.

The same file keeps the camera lenses, the landmark sample points, and the
keep-out radii in one place (`L.CAMERAS`), so moving a view moves the planting
rules with it.

## Inspecting the result without looking at it

There is no display here, so composition was driven by numbers. All tools run
against the saved file and print to the terminal.

```bash
# ray-cast a camera frustum: exactly what is visible, and how far away
KNAME=Hero SCOLS=64 SROWS=20 \
  blender --background garden.blend --python build/rayvis.py

# exposure, dynamic range and an ASCII luma map of any PNG
PNG=preview.png PCOLS=110 PROWS=24 \
  blender --background --python build/pngcheck.py

# what a camera frame sees, classified by colour class
KNAME=Hero blender --background garden.blend --python build/framecontent.py

# per-object screen coverage while building (analytic, no render)
python3 build/frameload.py /tmp/pl.txt hero        # needs GG_DEBUG output
KNAME=Hero OCOLS=100 OROWS=56 \
  blender --background garden.blend --python build/occlude.py

# quick camera experiments against the saved scene
CLOCS="36,-30,7.2" CTGT="6.2,-3.1,9.2" CLENS=24 \
  blender --background garden.blend --python build/camcheck.py

# texture sanity: variance, normal deviation, alpha coverage, wrap seams
blender --background --python build/texcheck.py

# browser viewer screenshot (Q takes ?cam= / &night=1 / &shot=1)
Q="?shot=1" ./build/webshot.sh /tmp/web.png 1440 810

# prove the browser scene is animating: diff two frames of the same page
A=/tmp/f1.png B=/tmp/f2.png blender --background --python build/imgdiff.py

# colour-class balance of any render - compare the WebGL port with Cycles
PNG=preview.png blender --background --python build/imgclass.py
```

`GG_DEBUG=1` makes the generator print every plant it places
(`PLANT kind x y scale`), which is what `frameload.py` and `occlude.py` chew on.

## Performance notes

- 869k triangles, 36 objects, 44 materials, 79 textures; the browser loads 82
  mesh primitives in one GLB.
- Terrain is one 40k-vertex grid; trees are merged into a single `Trees` mesh
  (one draw call for 60+ trees) with only koi kept separate so they can swim.
- Foliage cards are single quads with alpha; materials keep backface culling
  off so a card reads from both sides without doubled geometry.
- The GLB uses `EXT_meshopt_compression` (positions/normals/UVs quantised):
  37 MB total, of which the mesh data is a few MB and the rest is textures.
  The viewer needs the Meshopt decoder, which is bundled.
- Shadows in the browser: one 2048² directional shadow map over an 170 m box;
  `normalBias` is tuned for foliage cards, which are otherwise the classic
  self-shadowing artefact machine.
- Cycles renders the hero frame at 1920×1080 / 128 samples in about 25 s on the
  M4 Max; the same frame in EEVEE takes 2 s, which is why iteration happened in
  EEVEE and the final still in Cycles.

### What the numbers say

Exposure of the shipped stills, measured with `pngcheck.py` (linear luma, so
0.5 is roughly a mid-tone):

| render | mean | std | dark % | blown % |
| --- | --- | --- | --- | --- |
| `preview.png` (hero, Cycles) | 0.548 | 0.288 | 0.0 | 19.1 |
| `view_zen.png` | 0.226 | 0.159 | 12.8 | 0.7 |
| `view_water.png` | 0.266 | 0.111 | 0.0 | 0.0 |
| `view_aerial.png` | 0.229 | 0.084 | 0.0 | 0.0 |
| browser, hero, day | 0.478 | 0.309 | 0.6 | 11.3 |
| browser, zen preset | 0.262 | 0.159 | 3.6 | 0.2 |

The WebGL port lands within about ten percent of the Cycles frame on the same
camera, which is the point of driving both from the same metadata.

Ray visibility from the hero camera (`rayvis.py`), the composition contract the
planting budget is holding:

```
Pagoda 9.4% @49m   PondWater 3.0% @30m   ShoreRocks 2.2%   Terrain 1.8%
LilyPads 1.6%      GroundCover 1.4%      ShorePlants 1.0%  DistantRidges 1.0% @266m
sky 28.1%          depth spread: 28% under 10 m, 38% at 10-20 m, 18% at 20-40 m
```

## Known constraints

- Blender 5.3 specifics are baked into the script: the sky node's properties
  vary by `sky_type` (set defensively), exposure lives on `view_settings`,
  volumetric tile size only accepts `1/2/4/8/16`, the glTF exporter takes
  `export_vertex_color='ACTIVE'` and no `export_visibility`, and a world-level
  volume swallows the frame, so haze is a bounded `FogVolume` mesh — which also
  has to be hidden before any segmentation or ray check, or it answers every ray.
- Textures are baked at 1024² and the ORM packs are area-downsampled; a
  close-up on one rock at print resolution will show it.
- The stream and cascade hydrology is authored, not simulated: the water
  surface follows designed weirs, so it reads as a cascade rather than as a
  swimming pool with a slope.
- `preview.png` and `renders/` were rendered with the sun at 21.5° elevation
  and the sky's aerosol turned up for haze; the same scene at 5° elevation is a
  sunset with long shadows and a much darker garden.
