import sys, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy
t0=time.time()
from garden_lib import textures, materials, terrain, stage, geo, layout, rocks, water, pagoda, trees
stage.setup('BLENDER_EEVEE', samples=8)
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll)
water.pond_surface(M, coll); water.waterfall(M, coll); water.bridge(M, coll) if hasattr(water,'bridge') else None
water.pond_plants(M, coll) if hasattr(water,'pond_plants') else None
pagoda.build(M, coll)
print('pre %.1fs' % (time.time()-t0)); t=time.time()
st = trees.build(M, coll)
print('plants %.1fs' % (time.time()-t), st)
print('objects', len(coll.all_objects), 'verts', sum(len(o.data.vertices) for o in coll.all_objects if o.type=='MESH'))
stage.world(); stage.sun(); stage.hemi_fill()
for nm,(loc,tgt,lens) in {'pl1':((-13,-40,4.5),(-2,-8,5),38),'pl2':((19,-24,5.0),(-6,6,8),40),'pl3':((-30,-30,6.0),(-16,-2,6),40)}.items():
    cam = stage.camera(nm, loc, tgt, lens); bpy.context.scene.camera=cam
    bpy.context.scene.render.resolution_x=1100; bpy.context.scene.render.resolution_y=760
    bpy.context.scene.render.filepath='/tmp/pl_%s.png'%nm
    bpy.ops.render.render(write_still=True)
print('done %.1fs' % (time.time()-t0))
