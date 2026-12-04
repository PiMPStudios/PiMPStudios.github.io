import bpy, math, sys, os, time
from mathutils import Vector

ROOT = "/Users/tweaver/Developer/GitRepos/Model-Test/qwen3.8-27b-nvfp4/new"
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, "garden.blend"))
scene = bpy.context.scene

cp = bpy.context.preferences.addons['cycles'].preferences
cp.compute_device_type = 'METAL'
for d in cp.devices:
    d.use = True
scene.render.engine = 'CYCLES'
scene.cycles.device = 'GPU'
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.view_settings.view_transform = 'Filmic'
scene.view_settings.look = 'Medium High Contrast'

CAMS = {
    "hero": ((-27.5, -24.5, 3.4), (2.0, 3.0, 4.6), 34),
    "pagoda": ((9.0, -7.5, 2.4), (0.0, 0.5, 6.8), 40),
    "pond": ((-1.5, -21.5, 2.0), (15.0, -8.0, 0.6), 34),
    "zen": ((-24.5, 1.5, 2.2), (-12.5, 11.5, 1.2), 34),
}

def look_at(cam, target):
    d = Vector(target) - cam.location
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

which = sys.argv[-1].split("=", 1)[1] if "=" in sys.argv[-1] else "all"
names = [which] if which != "all" else list(CAMS)
for name in names:
    pos, tgt, lens = CAMS[name]
    cd = bpy.data.cameras.new(f"Cam_{name}")
    cd.lens = lens
    cd.clip_end = 500
    cam = bpy.data.objects.new(f"Cam_{name}", cd)
    scene.collection.objects.link(cam)
    cam.location = pos
    look_at(cam, tgt)
    scene.camera = cam
    out = os.path.join(ROOT, "work", f"t_{name}.png")
    t0 = time.time()
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print(f"RENDER {name} done in {time.time()-t0:.1f}s")
