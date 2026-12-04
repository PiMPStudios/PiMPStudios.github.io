"""Build the whole Japanese garden, then write out every deliverable.

    blender --background --factory-startup --python generate_garden.py

Produces, in the project root:

    garden.blend    the authored scene (animated: water, koi, falling petals)
    garden.glb      the same scene as glTF binary for the web viewer
    preview.png     a rendered hero view
    textures/*.png  the procedural PBR texture set (cached, regenerated on demand)

Environment switches:
    GARDEN_TEX_REFRESH=1   rebuild every texture instead of loading the cache
    GARDEN_ENGINE=Cycles   render the preview with Cycles (default EEVEE)
    GARDEN_SKIP_RENDER=1   skip preview.png (fast iteration on the export)
    GARDEN_SAMPLES=64      render samples
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import bpy                                                      # noqa: E402

from garden_lib import (anim, geo, layout as LY, materials,     # noqa: E402
                        pagoda, props, rocks, stage, terrain, textures, trees,
                        water)

T0 = time.time()
ENGINE = os.environ.get('GARDEN_ENGINE', 'BLENDER_EEVEE')
SAMPLES = int(os.environ.get('GARDEN_SAMPLES', '64'))
FRAMES = 240


def log(msg):
    print('[%6.1fs] %s' % (time.time() - T0, msg), flush=True)


def fresh_scene():
    """Factory-clean scene so repeat runs in one session are identical."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for cube in list(bpy.data.objects):
        bpy.data.objects.remove(cube, do_unlink=True)


def build_scene():
    stage.setup(ENGINE, samples=SAMPLES)
    log('engine %s / samples %d' % (bpy.context.scene.render.engine, SAMPLES))

    tex = textures.build_all(report=True)
    log('textures ready (%d sets)' % len(tex))
    M = materials.build_all(tex)
    log('materials ready (%d)' % len(M))

    coll = geo.collection('garden')
    counts = {}
    counts['terrain'] = len(terrain.build(M, coll))
    log('terrain + hills + distant wood')
    counts['rocks'] = len(rocks.build(M, coll))
    log('stone work (paths, platforms, rock groups)')
    counts['water'] = len(water.build(M, coll))
    log('pond, waterfall, rill, bridge, koi, reeds')
    counts['pagoda'] = len(pagoda.build(M, coll))
    log('five-story pagoda')
    counts['props'] = len(props.build(M, coll))
    log('lanterns, torii, fence, basin')
    counts['plants'] = len([o for o in coll.all_objects]) - sum(counts.values())
    trees.build(M, coll)
    log('cherry, maple, pine, bamboo, shrubs, moss, ferns, grass')

    # stage light and sky
    stage.world()
    stage.sun()
    stage.hemi_fill()
    stage.compositor_glare()
    log('sky, sun, fill, glare')
    return M, coll, tex


def animate(M, coll):
    anim.set_range(FRAMES)
    anim.drift_water(M, frames=FRAMES)
    nk = anim.swim_koi(coll, frames=FRAMES)
    anim.airborne_petals(M, coll)
    anim.fallen_petals(M, coll)
    log('motion: %d koi swimming, water drifting, petals falling' % nk)


def pack_and_save():
    try:
        bpy.ops.file.pack_all()
        log('textures packed into the .blend')
    except Exception as exc:                          # pragma: no cover
        log('pack skipped (%s)' % exc)
    bpy.context.scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'garden.blend'))
    log('saved garden.blend')


WEB_DECIMATE = (                      # ratio for the web copy, by mesh name
    (('far_forest',), 0.45),
    (('gravel_zen', 'gravel'), 0.50),
    (('terrain',), 0.55),
    (('rock', 'boulder', 'stone', 'disc', 'stair', 'curb', 'stepping'), 0.42),
    (('shell', 'tiles', 'col_', 'lat_', 'rail', 'roof', 'bracket', 'beam'), 0.62),
    # foliage cards and petals are the shape language of the garden: collapsing
    # them deletes whole cards, so only their structural meshes get trimmed
    (('tree_', 'shrub_', 'fern_', 'trunk', 'branch'), 0.65),
)


def web_optimize(coll):
    """Trim the heavy meshes for the glTF copy. garden.blend keeps full detail;
    the browser gets the version a laptop GPU actually wants."""
    done = set()
    n = 0
    for ob in coll.all_objects:
        if ob.type != 'MESH' or ob.data is None or ob.modifiers:
            continue
        me = ob.data
        if me.name in done:
            continue
        nv = len(me.vertices)
        if nv < 2200:
            continue
        for keys, ratio in WEB_DECIMATE:
            if any(me.name.startswith(k) or k in me.name for k in keys):
                done.add(me.name)
                md = ob.modifiers.new('webdec', 'DECIMATE')
                md.ratio = ratio
                md.use_collapse_triangulate = True
                try:
                    with bpy.context.temp_override(object=ob, active_object=ob,
                                                   selected_objects=[ob],
                                                   selected_editable_objects=[ob]):
                        bpy.ops.object.modifier_apply(modifier=md.name)
                    n += 1
                except Exception as exc:
                    ob.modifiers.remove(md)
                    print('   decimate skipped %s (%s)' % (me.name, exc))
                break
    tot = sum(len(o.data.vertices) for o in coll.all_objects if o.type == 'MESH' and o.data)
    log('web optimisation: %d meshes decimated, %s verts remain' % (n, format(tot, ',')))


def export_glb():
    path = os.path.join(ROOT, 'garden.glb')
    wanted = dict(
        export_format='GLB',
        use_visible=True,
        export_yup=True,
        export_apply=True,
        export_materials='EXPORT',
        export_image_format='AUTO',
        export_extras=True,
        export_animations=True,
        export_animation_mode='SCENE',
        export_frame_range=False,
        export_force_sampling=True,
        export_skins=False,
        export_morph=False,
        export_cameras=True,
        export_lights=True,
        export_normals=True,
        export_vertex_color='MATERIAL',
        export_attributes=False,
        export_gpu_instances=False,
    )
    known = {p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
    opts = {'filepath': path}
    for k, v in wanted.items():
        if k in known:
            opts[k] = v
        else:
            log('   export option not in this exporter: %s' % k)
    try:
        opts['export_vertex_color'] = 'MATERIAL'
    except Exception:
        pass
    bpy.context.scene.frame_set(1)
    bpy.ops.export_scene.gltf(**opts)
    sz = os.path.getsize(path) / 1e6 if os.path.exists(path) else 0
    log('saved garden.glb (%.1f MB)' % sz)
    return sz


def render_preview():
    if os.environ.get('GARDEN_SKIP_RENDER'):
        log('preview render skipped')
        return None
    sc = bpy.context.scene
    sc.render.resolution_x = 1800
    sc.render.resolution_y = 1012
    sc.render.resolution_percentage = 100
    cam = stage.camera('preview', (33.0, -56.0, 13.0), (-7.0, 2.0, 12.5), 31)
    sc.camera = cam
    sc.frame_set(int(FRAMES * 0.35))
    sc.render.filepath = os.path.join(ROOT, 'preview.png')
    bpy.ops.render.render(write_still=True)
    sc.frame_set(1)
    log('saved preview.png')
    return sc.render.filepath


def stats(coll):
    nv = 0
    nm = 0
    for ob in coll.all_objects:
        if ob.type == 'MESH':
            nm += 1
            nv += len(ob.data.vertices)
    log('scene: %d mesh objects, %s vertices' % (nm, format(nv, ',')))


if __name__ == '__main__':
    fresh_scene()
    M, coll, tex = build_scene()
    animate(M, coll)
    stats(coll)
    pack_and_save()
    web_optimize(coll)
    export_glb()
    render_preview()
    log('done - garden.blend, garden.glb, preview.png')
