import bpy, math
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.cycles.samples = 48
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.view_settings.view_transform = 'Filmic'
cam = bpy.data.objects.get("Camera") or bpy.context.scene.camera
# temp camera close to story-2 south roof
cam_data = bpy.data.cameras.new("tmpcam")
cam_obj = bpy.data.objects.new("tmpcam", cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = (0.0, -13.5, 6.5)
# aim at story-2 roof (z ~ 5.6)
target = Vector((0.0, 0.0, 6.0))
d = (target - cam_obj.location).normalized()
cam_obj.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam_obj
scene.render.filepath = "work/t_roofclose.png"
bpy.ops.render.render(write_still=True)
print("DONE")
