import sys, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy
from garden_lib import textures, materials, terrain, stage, geo, layout, rocks, water, pagoda, trees, props
stage.setup('BLENDER_EEVEE', samples=8)
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll)
water.pond_surface(M, coll); water.waterfall(M, coll)
pagoda.build(M, coll)
try:
    st = props.build(M, coll); print('props', st, 'objs', len(coll.all_objects))
except Exception as e:
    import traceback; traceback.print_exc()
stage.world(); stage.sun(); stage.hemi_fill()
for nm,(loc,tgt,lens) in {'pr_lantern':((-6.5,-30.5,1.7),(-4.2,-33.5,1.6),40),
                          'pr_torii':((0.0,-46.0,2.2),(0,-34,3.6),45),
                          'pr_fence':((40.0,26.0,2.4),(48,24,1.4),45)}.items():
    cam = stage.camera(nm, loc, tgt, lens); bpy.context.scene.camera=cam
    bpy.context.scene.render.resolution_x=1000; bpy.context.scene.render.resolution_y=700
    bpy.context.scene.render.filepath='/tmp/pr_%s.png'%nm
    bpy.ops.render.render(write_still=True)
print('done')
