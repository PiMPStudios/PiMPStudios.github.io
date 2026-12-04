import bpy, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, 'garden.blend'))
seen = {}
tot = 0
for me in bpy.data.meshes:
    n = len(me.vertices)
    nf = sum(len(p.vertices) - 2 for p in me.polygons)
    seen[me.name] = (n, nf)
    tot += n
print('unique meshes %d  unique verts %s' % (len(seen), format(tot, ',')))
for k, v in sorted(seen.items(), key=lambda kv: -kv[1][0])[:18]:
    print('   %-30s verts %8s tris %8s' % (k, format(v[0], ','), format(v[1], ',')))
# object instances
inst = {}
for ob in bpy.data.objects:
    if ob.type == 'MESH' and ob.data:
        inst[ob.data.name] = inst.get(ob.data.name, 0) + 1
print('objects', len([o for o in bpy.data.objects if o.type == 'MESH']))
