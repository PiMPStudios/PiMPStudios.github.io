import sys, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy
t0 = time.time()
def T(msg): print('[%6.1fs] %s' % (time.time()-t0, msg), flush=True)
from garden_lib import textures, materials, terrain, stage, geo, layout, rocks, water, pagoda
stage.setup('BLENDER_EEVEE', samples=12)
tex = textures.build_all()
M = materials.build_all(tex); T('mats')
coll = geo.collection('garden')
terrain.build(M, coll); T('terrain %d objs' % len(coll.all_objects))
try:
    rocks.build(M, coll); T('rocks %d objs' % len(coll.all_objects))
except Exception as e:
    import traceback; traceback.print_exc(); T('ROCKS FAILED')
try:
    water.pond_surface(M, coll); water.waterfall(M, coll); T('water')
except Exception as e:
    import traceback; traceback.print_exc(); T('WATER FAILED')
try:
    pagoda.build(M, coll); T('pagoda %d objs' % len(coll.all_objects))
except Exception as e:
    import traceback; traceback.print_exc(); T('PAGODA FAILED')
stage.world(); stage.sun(); stage.hemi_fill()
for nm in ('hero', 'pagoda_close'):
    v = stage.VIEWS[nm]
    cam = stage.camera(nm, v['loc'], v['target'], v['lens']); bpy.context.scene.camera = cam
    bpy.context.scene.render.resolution_x = 960; bpy.context.scene.render.resolution_y = 600
    bpy.context.scene.render.filepath = '/tmp/s2_%s.png' % nm
    bpy.ops.render.render(write_still=True); T('render ' + nm)
print('objects in garden:', len(coll.all_objects))
print('verts:', sum(len(o.data.vertices) for o in coll.all_objects if o.type=='MESH'))
