import bpy, math
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.cycles.samples = 48
scene.render.resolution_x = 960
scene.render.resolution_y = 540
cam_data = bpy.data.cameras.new("tmpcam")
cam_obj = bpy.data.objects.new("tmpcam", cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = (9.0, -11.0, 11.5)
target = Vector((0.0, 0.0, 5.8))
d = (target - cam_obj.location).normalized()
cam_obj.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam_obj
scene.render.filepath = "work/t_roofclose2.png"
bpy.ops.render.render(write_still=True)
print("DONE")
