import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from garden_lib import textures, materials, terrain, geo
tex = textures.build_all(); M = materials.build_all(tex)
coll = geo.collection('garden')
terr = terrain.build(M, coll)[0]
me = terr.data
print('polys', len(me.polygons), 'all_smooth', all(p.use_smooth for p in me.polygons))
print('has_custom_normals', getattr(me,'has_custom_normals',None))
if getattr(me,'has_custom_normals',False):
    n = np.empty(len(me.loops)*3, dtype=np.float32)
    me.loops.foreach_get('normal', n)
    n = n.reshape(-1,3)
    # count distinct loop normals vs face normals
    fn = np.empty(len(me.polygons)*3, dtype=np.float32); me.polygons.foreach_get('normal', fn); fn=fn.reshape(-1,3)
    # angle between loop normal and its face normal
    ls=np.linalg.norm(n,axis=1); fs=np.linalg.norm(fn,axis=1)
    # build loop->face
    lt=np.fromiter((p.loop_total for p in me.polygons), dtype=np.int64, count=len(me.polygons))
    fi=np.repeat(np.arange(len(me.polygons)), lt)
    ang=np.degrees(np.arccos(np.clip((n[fi]*fn).sum(1)/(ls[fi]*fs[fi]+1e-9),-1,1)))
    print('loop-vs-face angle: mean %.2f  p95 %.2f  max %.2f' % (ang.mean(), np.percentile(ang,95), ang.max()))
# vertex colour variance between neighbouring grid vertices
if me.color_attributes:
    ca=np.empty(len(me.vertices)*4, dtype=np.float32); me.color_attributes[0].data.foreach_get('value', ca); ca=ca.reshape(-1,4)
    g=ca[:,:3].reshape(248,248,3)
    dv=np.abs(g[1:]-g[:-1]).mean(); dh=np.abs(g[:,1:]-g[:,:-1]).mean()
    print('vcol mean %.3f  neighbour diff  drow %.4f  dcol %.4f' % (ca[:,:3].mean(), dv, dh))
    print('vcol p5 %.3f p95 %.3f' % tuple(np.percentile(ca[:,:3],[5,95])))
