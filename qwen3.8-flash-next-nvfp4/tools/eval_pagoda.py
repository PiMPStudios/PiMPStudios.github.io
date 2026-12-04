import sys, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy
from garden_lib import textures, materials, terrain, stage, geo, layout, rocks, water, pagoda
stage.setup('BLENDER_EEVEE', samples=8)
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll); rocks.build(M, coll)
water.pond_surface(M, coll); water.waterfall(M, coll)
pagoda.build(M, coll)
stage.world(); stage.sun(); stage.hemi_fill()
views = {
 'side':   ((0.0, -58.0, 15.0), (0,0,15.5), 60),
 'three4': ((30.0, -46.0, 9.0), (0,2,14), 50),
 'eave':   ((9.0, -12.0, 5.2), (2,-2,6.5), 35),
}
for nm,(loc,tgt,lens) in views.items():
    cam = stage.camera(nm, loc, tgt, lens); bpy.context.scene.camera = cam
    bpy.context.scene.render.resolution_x=1100; bpy.context.scene.render.resolution_y=760
    bpy.context.scene.render.filepath='/tmp/pg_%s.png'%nm
    bpy.ops.render.render(write_still=True)
print('done')
