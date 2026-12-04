"""Ground-aware camera shots for review."""
import sys, os, time, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from garden_lib import textures, materials, terrain, stage, geo, layout as LY, rocks, water, pagoda, trees, props
EYE = 1.62
def cam_at(name, pos, look, lens=42):
    x, y = pos[0], pos[1]
    z = LY.ground_h(x, y) + (pos[2] if len(pos) > 2 else EYE)
    lz = look[2] if len(look)>2 else LY.ground_h(look[0],look[1]) + 2.0
    return stage.camera(name, (x,y,z), (look[0],look[1],lz), lens)
def build_all_scene(want_trees=True, want_props=True):
    stage.setup('BLENDER_EEVEE', samples=int(os.environ.get('SAMPLES','16')))
    tex = textures.build_all(); M = materials.build_all(tex)
    coll = geo.collection('garden')
    import os as _os
    if _os.environ.get('FLATVCOL'):
        import garden_lib.terrain as _T
        _orig = _T.terrain_paint
        _T.terrain_paint = lambda V: np.ones((len(V), 3))
    terrain.build(M, coll); rocks.build(M, coll)
    water.pond_surface(M, coll); water.waterfall(M, coll)
    pagoda.build(M, coll)
    import os as _o2
    if _o2.environ.get('NOPROPS') != '1': props.build(M, coll)
    if _o2.environ.get('NOTREES') != '1': trees.build(M, coll)
    for pat in os.environ.get('HIDE', '').split(','):
        if not pat:
            continue
        for ob in coll.all_objects:
            if pat in ob.name:
                ob.hide_render = True
    redify = os.environ.get('REDIFY')
    if redify:
        red = bpy.data.materials.new('RED'); red.use_nodes = True
        rb = red.node_tree.nodes.get('Principled BSDF')
        rb.inputs['Base Color'].default_value = (0.8, 0.02, 0.02, 1)
        rb.inputs['Roughness'].default_value = 0.6
        for ob in coll.all_objects:
            if ob.type != 'MESH':
                continue
            for slot in ob.material_slots:
                nm = getattr(slot.material, 'name', '') or ''
                if any(t in nm for t in redify.split(',')):
                    slot.material = red
    mat = os.environ.get('MATMUT')
    if mat:
        m = bpy.data.materials.get('M_' + mat)
        if m:
            for n in m.node_tree.nodes:
                if n.type == 'NORMAL_MAP':
                    n.inputs['Strength'].default_value = 0.0
                    print('matmut: zeroed normal map on', mat)
    nosh = os.environ.get('NOSUNSHADOW') == '1'
    hid = os.environ.get('HIDEROCKS') == '1'
    if hid:
        for ob in coll.all_objects:
            if 'rocks' in ob.name:
                ob.hide_render = True
    stage.world(); sunob = stage.sun(); stage.hemi_fill()
    if nosh:
        sunob.visible_shadow = False
    return M, coll
if __name__ == '__main__':
    t0=time.time()
    M, coll = build_all_scene()
    print('scene %.1fs objs %d verts %d' % (time.time()-t0, len(coll.all_objects), sum(len(o.data.vertices) for o in coll.all_objects if o.type=='MESH')), flush=True)
    shots = json.loads(os.environ.get('SHOTS','[]'))
    for sh in shots:
        cam = cam_at(sh['name'], tuple(sh['pos']), tuple(sh['look']), sh.get('lens',42))
        bpy.context.scene.camera = cam
        if sh.get('night'):
            stage.world(night=True, strength=0.06)
            for ob in bpy.data.objects:
                if ob.type == 'LIGHT' and ob.data.type == 'SUN':
                    ob.data.energy = 0.06
                    ob.data.color = (0.62, 0.72, 1.0)
        bpy.context.scene.render.resolution_x=int(sh.get('w',1200)); bpy.context.scene.render.resolution_y=int(sh.get('h',800))
        bpy.context.scene.render.filepath = '/tmp/shot_%s.png' % sh['name']
        bpy.ops.render.render(write_still=True)
        print('shot %s %.1fs' % (sh['name'], time.time()-t0), flush=True)
