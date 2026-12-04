import sys, os, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy
t0 = time.time()
from garden_lib import textures, materials, terrain, stage, geo
stage.setup('BLENDER_EEVEE', samples=16)
tex = textures.build_all()
print('TEXTURES %.1fs' % (time.time() - t0))
M = materials.build_all(tex)
print('MATS', len(M), '%.1fs' % (time.time() - t0))
coll = geo.collection('garden')
terrain.build(M, coll)
print('TERRAIN %.1fs  verts=%d' % (time.time() - t0, sum(len(o.data.vertices) for o in coll.all_objects)))
stage.world(); stage.sun(); stage.hemi_fill()
try: stage.compositor_glare()
except Exception as e: print('glare fail', e)
import math
cam = stage.camera('t', stage.VIEWS['hero']['loc'], stage.VIEWS['hero']['target'], 40)
bpy.context.scene.camera = cam
bpy.context.scene.render.resolution_x = 900; bpy.context.scene.render.resolution_y = 560
bpy.context.scene.render.filepath = '/tmp/smoke_hero.png'
t = time.time(); bpy.ops.render.render(write_still=True); print('RENDER %.1fs' % (time.time() - t))
