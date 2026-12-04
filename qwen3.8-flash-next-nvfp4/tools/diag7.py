import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import bpy, numpy as np
from garden_lib import textures, materials, geo, layout as LY, rocks
rng = np.random.default_rng(7)
bad = 0; tot = 0
for i in range(12):
    x, y = rng.uniform(-30,-10), rng.uniform(-20,10)
    ob = rocks.place_rock(x, y, LY.ground_at(x,y), 1.0, rng)
    V = np.empty(len(ob.data.vertices)*3, dtype=np.float32); ob.data.vertices.foreach_get('co', V); V=V.reshape(-1,3)
    N = np.empty(len(ob.data.polygons)*3, dtype=np.float32); ob.data.polygons.foreach_get('normal', N); N=N.reshape(-1,3)
    PV = np.empty(len(ob.data.polygons)*3, dtype=np.float32); ob.data.polygons.foreach_get('center', PV); PV=PV.reshape(-1,3)
    c = V.mean(0)
    d = ((PV-c)*N).sum(1)
    bad += int((d<0).sum()); tot += len(d)
    if i<3: print('rock%d inward faces %d/%d' % (i, int((d<0).sum()), len(d)))
print('TOTAL inward %d/%d' % (bad, tot))
