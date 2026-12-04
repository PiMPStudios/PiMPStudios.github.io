# KOMOREBI — A Japanese Pagoda Garden

A fully procedural Japanese temple garden built with **Blender 5.3 / bpy**, exported to **glTF**, and presented as a self-contained **Three.js** interactive experience.

![Komorebi preview](preview.png)

---

## Deliverables

| File | Description |
| --- | --- |
| `index.html` | **Standalone interactive viewer.** ~61 MB. The GLB, Three.js and every shader are embedded; no server, no network, no external assets. |
| `garden.blend` | Complete editable Blender project. Textures are packed into the file. Includes the garden, preview collection, sun/world, cameras and render settings. |
| `garden.glb` | Optimized glTF 2.0 export of the environment. ~45 MB, 799k triangles, 45 PBR materials, 58 embedded texture maps. |
| `generate_garden.py` | Reproducible Blender Python build script: textures → materials → terrain → architecture → vegetation → props → render/export. |
| `preview.png` | 1920 × 1080 Cycles hero render (160 samples + OpenImageDenoise). |
| `README.md` | This document. |

Additional beauty shots: `previews/final_pond.png`, `previews/viewer_final_day.png`, `previews/viewer_final_night.png`.
Build sources are in `build/` and generated texture maps in `textures/`.

**Validated:** rendered in Blender 5.3 with Cycles on Apple Metal; the standalone HTML was opened from `file://` in Chrome (ANGLE/Metal, WebGL2) and exercised in orbit, day/night and first-person modes.

---

## Quick start

1. Double-click **`index.html`** (or open it in any modern browser).
2. Wait a few seconds while the embedded garden is decoded.
3. Drag to orbit, scroll to zoom.

The viewer was validated in Chrome with WebGL2 via ANGLE/Metal. A desktop GPU is recommended; the file is large because the entire 3D environment is embedded for offline `file://` use.

### Controls

| Action | Mouse / Key |
| --- | --- |
| Orbit | Left-drag |
| Zoom | Mouse wheel / pinch |
| Pan | Right-drag |
| Day / Night | `N` or the Day/Night button |
| First-person walk | `W` or the walk button; click the canvas to lock the pointer |
| Move / look | `WASD` + mouse; `Shift` to run |
| Leave walk mode | `Esc` |
| Reset camera | `R` |
| Fullscreen | `F` |
| Hide interface | `H` |

Walk mode follows the terrain, blocks water and the pagoda platform, and has a gentle head-bob.

---

## The environment

- **Five-story pagoda** (≈26 m including the finial): individually generated ceramic tiled roofs with a concave sweep and upturned corners, hip ridges, eave-end tile discs, rafters, plaster soffits, vermilion columns and beams, three-tier bracket sets, lattice and shoji windows, doors with gold studs, verandas and railings, a raised stone platform with courses, paving and a wide stair, and a gilded *sōrin* finial with nine rings, flame blades and a sacred jewel.
- **Koi pond**: organic shoreline with boulders and reeds, lily pads and lotus flowers, six animated koi, a three-tier waterfall and a dark pond bed. A hand-built arched wooden bridge crosses the outflow stream.
- **Torii gate** with curved *kasagi*, black-capped lintel, plaque, straw *shimenawa* and folded paper *shide*.
- **Zen garden** with a generated raked-gravel map (parallel lines and concentric rings around three standing stones), stone curb and bamboo screen.
- **Garden**: seven cherry trees, five maples, six sculpted pines, two bamboo groves, clipped shrubs, ferns, grass, moss, fallen petals, rock groups, a *tsukubai* basin with bamboo spout and ladle, a bench, a wind chime, stone lanterns, rustic fences and a long stepping-stone approach.
- **Landscape**: sculpted terrain with hills, a pond basin, stream channel and waterfall outcrop; distant mountain ridges; atmospheric fog in the viewer.
- **Materials**: every surface uses procedurally generated PBR maps (base colour, roughness, tangent normal) created with numpy inside Blender. No external textures were used.
- **Lighting**: Cycles previews use a custom-gradient sky, warm late-afternoon sun, bounce fill, AgX and denoising. The web viewer has its own art-directed sky, sun, hemisphere ambient, fog, soft shadows and optional bloom.

---

## Technical notes

### Blender / generation
- Built headlessly with Blender 5.3 using only `bpy`, `bmesh`, `mathutils` and `numpy`.
- Custom mesh generators for beveled boxes, tubes with parallel-transport frames, lathes, grids, rocks, roofs, slats, cards and terrain.
- Thousands of repeated pieces are merged per material/group to keep draw calls low; the foliage, grass, petals and distant hills are batched.
- Alpha-cutout foliage uses custom outward normals to shade like a volume, plus a GPU wind deformation in the viewer. Cherry canopies use three texture variants to break repetition.
- Textures are generated at 512–1024 px, JPEG for colour where possible and PNG for alpha/normal maps, and packed into the `.blend` and embedded in the GLB.
- The exporter applies Smooth-by-Angle modifiers and writes standard glTF PBR materials with `KHR_materials_emissive_strength`, clearcoat, IOR and transmission extensions.

### Web viewer
- Three.js r180, bundled locally with esbuild into a single IIFE; no CDN or network requests.
- Custom sky shader with a day/night gradient, drifting clouds, sun and moon discs, and procedural stars.
- Custom water shader: analytic multi-wave normals, fresnel sky reflection, sun glints, animated ripple detail and fog; koi are visible through the surface.
- Animated waterfall shader with scrolling foam streaks and edge softness.
- Instanced drifting petals, firefly point shader, koi path animation with a vertex-space body wave, lanterns with point lights and emissive shoji windows.
- Day/night crossfade updates the sun, hemisphere, fog, exposure, bloom, sky, lantern lights and emissive materials together.
- UnrealBloom + ACES tone mapping + 4× MSAA render target; 2048² PCF soft shadow map.
- Orbit camera with damping and panning, pointer-locked first-person mode, responsive resizing, fullscreen and a loading screen.

### Performance
The environment is intentionally detailed rather than low-poly: **~799k triangles, 79 meshes, 45 materials, 58 embedded textures**. The web build relies on merged geometry, shared materials, alpha-tested (not sorted) foliage, instancing for petals, a 2048 shadow map and a single bloom pass. On an Apple M4 Max it runs smoothly at 1600 × 900; integrated GPUs and mobile devices should be given time to load and may need a reduced window size.

---

## Reproducing the build

Requirements: **Blender 5.3** with its bundled Python/numpy. Cycles GPU is optional but recommended for the previews.

```bash
# Full scene, export, hero render, preview.png
blender -b --factory-startup --python generate_garden.py

# Skip extra cameras; increase samples
RENDER=hero SAMPLES=160 blender -b --factory-startup --python generate_garden.py

# Fast rebuild of garden.blend + garden.glb only (no Cycles renders, ~10 s)
blender -b --factory-startup --python build/rebuild_norender.py
```

Outputs: `garden.blend`, `garden.glb`, `preview.png`, and `previews/<camera>.png`.
Textures are cached in `textures/` and regenerated automatically if missing. The script is deterministic (fixed random seeds), so a clean run reproduces the same garden.

### Rebuilding the standalone HTML

```bash
npm install
npx esbuild build/viewer.js --bundle --format=iife --minify --target=es2020 \
  --outfile=build/viewer.bundle.js
python3 build/build_html.py          # embeds garden.glb + bundle into index.html
```

The viewer source lives in `build/viewer.js`; the UI shell is `build/template.html`.
`build/test_final.js` is a Puppeteer smoke test (Chrome + WebGL2) used to capture the viewer screenshots.
`build/render_final2.py` re-renders `preview.png` and `previews/final_pond.png` from the saved `.blend`.

The final `garden.blend` uses `Cam_Hero` at a 30 mm lens from the south approach and renders at 1920 × 1080 / 160 samples. `Cam_Pond`, `Cam_Walk`, `Cam_Aerial` and `Cam_Detail` are also included for editing.

---

## Notes & limitations
- The GLB is embedded base64 in `index.html`; the resulting 61 MB page is deliberate, so the experience works from `file://` with no local server.
- Distant mountains are intentionally simplified silhouettes; the garden is the focus.
- First-person mode follows the terrain and does not climb the pagoda or the bridge; water and the platform footprint are blocked.
- No audio is included.
- All geometry and textures are original procedural work. Three.js is MIT licensed; see `package.json` for the development dependencies.

*Komorebi (木漏れ日): sunlight filtering through the leaves.*
