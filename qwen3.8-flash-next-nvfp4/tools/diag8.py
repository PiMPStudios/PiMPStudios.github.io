import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from garden_lib import textures, materials, geo, layout as LY, rocks, trees
# ---- 1. rock albedo as actually sampled
tex = textures.build_all(); M = materials.build_all(tex)
rng = np.random.default_rng(7)
img = bpy.data.images.load(os.path.abspath('textures/T_granite_mossy_C.png'), check_existing=False)
W,H = img.size
buf = np.empty(W*H*4, dtype=np.float32); img.pixels.foreach_get(buf)
im = buf.reshape(H,W,4)[..., :3]      # bpy gives linear float already for sRGB images
imL = im[::-1]                         # bpy rows start at bottom
acc=[]
for i in range(6):
    ob = rocks.place_rock(20+i, 15, LY.ground_at(20+i,15), 1.0, rng)
    me=ob.data
    uv=np.empty(len(me.loops)*2, dtype=np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv=uv.reshape(-1,2)
    px = imL[(uv[:,1]*(H-1)).astype(int)%H, (uv[:,0]*(W-1)).astype(int)%W]
    acc.append(px.mean(0))
print('rock mean linear albedo: %s' % np.mean(acc,0).round(4))
uv_all = imL.reshape(-1,3).mean(0); print('texture mean linear albedo: %s' % uv_all.round(4))
# ---- 2. sakura branch architecture
r = np.random.default_rng(11)
parts, h = trees.sakura(r, seed=11)
tot=0
for p in parts:
    if p.get('matname') != 'bark_cherry': continue
    me=p.data
    V=np.empty(len(me.vertices)*3,dtype=np.float32); me.vertices.foreach_get('co',V); V=V.reshape(-1,3)
    zs=V[:,2]; print('trunk/bark mesh: verts %d  z range %.2f..%.2f  xy extent %.2f' % (len(V), zs.min(), zs.max(), np.hypot(V[:,0].max(),V[:,1].max())))
print('reported height', h)
# branch length distribution via re-running the generator directly
items=[];tips=[];fpts=[]
r2=np.random.default_rng(11)
h2=9.0; lean=r2.normal(0,0.10,2); crown=None
import math
trees._grow(r2,(0,0,0),(lean[0],lean[1],1.0),h2*0.40,0.30,1,items,tips,spread=0.30,droop=-0.30,segs=4,lenfac=0.92,radfac=0.66,fpts=fpts)
nlimb=6; crown_c=np.array([lean[0]*h2*0.5,lean[1]*h2*0.5,h2*0.52])
for i in range(nlimb):
    a=i/nlimb*6.283+r2.uniform(-0.3,0.3); up=r2.uniform(0.80,1.45)
    d=np.array([math.cos(a)*0.62, math.sin(a)*0.62, up]); zz=h2*(0.42+0.16*r2.uniform(0,1))
    base=np.array([crown_c[0],crown_c[1],zz])+np.array([math.cos(a),math.sin(a),0.0])*0.30
    trees._grow(r2,base,d,h2*r2.uniform(0.22,0.33),0.165,3,items,tips,spread=0.62,droop=0.42,segs=5,lenfac=0.70,radfac=0.56,fpts=fpts)
L=[(np.linalg.norm(np.asarray(p[-1])-np.asarray(p[0])), np.asarray(p[-1])[2]-np.asarray(p[0])[2], r0) for p,r0,r1 in items]
L=np.array(L)
print('branches n=%d  len mean %.2f max %.2f | dz mean %.2f min %.2f' % (len(L), L[:,0].mean(), L[:,0].max(), L[:,1].mean(), L[:,1].min()))
print('dz/len: mean %.2f  frac below -0.3: %.2f' % ((L[:,1]/np.maximum(L[:,0],1e-6)).mean(), float((L[:,1]/np.maximum(L[:,0],1e-6) < -0.3).mean())))
