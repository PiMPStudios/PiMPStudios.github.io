"""Composition checker: per-object screen coverage for a camera.

    CLOCS=-31,41,8 CTGT=1,2,9 CLENS=40 blender --background file.blend \
        --python build/camcheck.py

Prints coverage %, screen bounding box (0..1, origin top-left) and mean luma
for every mesh, then a luma map of the full frame.
"""
import os
import bpy
import numpy as np

sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
for nm, val in (("taa_render_samples", 2), ):
    if hasattr(sc.eevee, nm):
        setattr(sc.eevee, nm, val)
sc.render.resolution_x = 220
sc.render.resolution_y = 124
sc.render.film_transparent = True
sc.render.image_settings.color_mode = 'RGBA'

clo = os.environ.get("CLOCS")
if clo:
    cam = bpy.data.objects.get("CamCheck")
    if cam is None:
        cd = bpy.data.cameras.new("CamCheck")
        cam = bpy.data.objects.new("CamCheck", cd)
        sc.collection.objects.link(cam)
    cam.data.lens = float(os.environ.get("CLENS", "40"))
    cam.location = [float(v) for v in clo.split(",")]
    tgt = [float(v) for v in os.environ.get("CTGT", "0,0,0").split(",")]
    from mathutils import Vector
    d = Vector(tgt) - Vector(cam.location)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
cam = sc.camera

objs = [o for o in bpy.data.objects if o.type == 'MESH']
WORLD = sc.world
orig = WORLD.node_tree.nodes["Background"].inputs['Strength'].default_value

# full frame first
for o in objs:
    o.hide_render = False
sc.render.filepath = '/tmp/cc_full.png'
bpy.ops.render.render(write_still=True)


def load_rgba(path):
    img = bpy.data.images.load(path)
    H, W = img.size[1], img.size[0]
    a = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1]
    bpy.data.images.remove(img)
    return a


full = load_rgba('/tmp/cc_full.png')
W, H = full.shape[1], full.shape[0]
lum = full[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722])

WORLD.node_tree.nodes["Background"].inputs['Strength'].default_value = 0.0
rows = []
for ob in objs:
    for o in objs:
        o.hide_render = (o is not ob)
    sc.render.filepath = '/tmp/cc_iso.png'
    bpy.ops.render.render(write_still=True)
    a = load_rgba('/tmp/cc_iso.png')
    m = a[:, :, 3] > 0.05
    cov = float(m.mean()) * 100
    if cov > 0.02:
        ys, xs = np.where(m)
        bb = (xs.min() / W, xs.max() / W, ys.min() / H, ys.max() / H)
        l0 = float((a[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722]))[m].mean())
    else:
        bb = (float('nan'),) * 4
        l0 = 0.0
    rows.append((ob.name, cov, bb, l0))
WORLD.node_tree.nodes["Background"].inputs['Strength'].default_value = orig
for o in objs:
    o.hide_render = False

print("CAM %s -> %s lens %s" % (tuple(round(v, 1) for v in cam.location),
                                os.environ.get("CTGT", "?"), round(cam.data.lens, 1)))
for nm, cov, bb, l0 in sorted(rows, key=lambda x: -x[1])[:20]:
    print("  %-20s %5.1f%%  x[%.2f-%.2f] y[%.2f-%.2f] luma=%.3f" % (
        nm, cov, bb[0], bb[1], bb[2], bb[3], l0))
RAMP = " .,-~:=+*coO%#@&"
ROWS_ = int(os.environ.get("CROWS", "24"))
COLS_ = int(os.environ.get("CCOLS", "100"))
ys = np.linspace(0, H, ROWS_ + 1).astype(int)
xs = np.linspace(0, W, COLS_ + 1).astype(int)
print("frame luma:")
for r in range(ROWS_):
    line = "".join(RAMP[min(len(RAMP) - 1, int(lum[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() * (len(RAMP) - 1) * 1.15))]
                   for c in range(COLS_))
    print("%02d|%s|" % (r, line))
