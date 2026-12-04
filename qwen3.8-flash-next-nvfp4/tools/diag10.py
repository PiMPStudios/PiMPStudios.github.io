import bpy, numpy as np, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from garden_lib import textures, materials, terrain, stage, geo, layout as LY, rocks
stage.setup('BLENDER_EEVEE', samples=12)
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terrain.build(M, coll)
rg = rocks.rock_groups(M, coll)[0]
me = rg.data
print('slots', [m.name if m else None for m in me.materials])
mi = np.empty(len(me.polygons), dtype=np.int32); me.polygons.foreach_get('material_index', mi)
u, c = np.unique(mi, return_counts=True)
print('material_index hist', dict(zip(u.tolist(), c.tolist())))
uv=np.empty(len(me.loops)*2,dtype=np.float32); me.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2)
print('uv range u[%.3f,%.3f] v[%.3f,%.3f]' % (uv[:,0].min(),uv[:,0].max(),uv[:,1].min(),uv[:,1].max()))
img = bpy.data.images.load(os.path.abspath('textures/T_granite_mossy_C.png'), check_existing=False)
W,H=img.size; buf=np.empty(W*H*4,dtype=np.float32); img.pixels.foreach_get(buf); im=buf.reshape(H,W,4)[..., :3][::-1]
px = im[(uv[:,1]*(H-1)).astype(int)%H, (uv[:,0]*(W-1)).astype(int)%W]
print('sampled mean linear albedo %s' % px.mean(0).round(4))
# isolated test spheres
import math
for i,(nm,mm) in enumerate((('sph_mossy',M['mossy_stone']),('sph_granite',M['granite']),('sph_ground',M['ground']))):
    ob = geo.sphere(nm, r=0.8, segs=24, rings=16, coll=coll, mat=mm, uv_scale=0.6)
    geo.transform(ob, loc=(-2+i*2.2, -12.0, 0.9)); geo.xform_mesh(ob)
stage.world(); stage.sun(); stage.hemi_fill()
cam = stage.camera('c', (0.6, -8.0, 1.6), (0.0, -12.0, 0.9), 45)
bpy.context.scene.camera = cam
sc=bpy.context.scene; sc.render.resolution_x=680; sc.render.resolution_y=380
sc.render.filepath='/tmp/spheres.png'; bpy.ops.render.render(write_still=True)
print('rendered spheres')

# ---- isolated material comparison, numeric
import numpy as _np
img = bpy.data.images.load('/tmp/spheres.png', check_existing=False)
W2, H2 = img.size
buf = _np.empty(W2*H2*4, dtype=_np.float32); img.pixels.foreach_get(buf)
arr = buf.reshape(H2, W2, 4)
print('LEFT(mossy) mean %s   RIGHT(ground) mean %s' % (
    arr[:, 60:230, :3].mean(axis=(0, 1)).round(3), arr[:, 560:660, :3].mean(axis=(0, 1)).round(3)))
