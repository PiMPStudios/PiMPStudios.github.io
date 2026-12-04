import bpy
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = 'GPU'
except Exception as e:
    print("GPU fail:", e)
scene.cycles.samples = 128
scene.cycles.use_denoising = True
scene.render.resolution_x = 1600
scene.render.resolution_y = 900
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = 'Filmic'
cam = bpy.data.objects.get("HeroCam")
if cam:
    scene.camera = cam
scene.render.filepath = "preview.png"
bpy.ops.render.render(write_still=True)
print("PREVIEW DONE")
