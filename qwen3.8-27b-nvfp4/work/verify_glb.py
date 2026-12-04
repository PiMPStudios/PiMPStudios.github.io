import bpy, math
from mathutils import Vector
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.render.filepath = "work/t_glb_check.png"
# clear default objects
bpy.ops.object.select_all(action='DESELECT')
for ob in list(bpy.data.objects):
    if ob.type == 'MESH' and ob.name in ("Cube",):
        bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.import_scene.gltf(filepath="garden.glb")
# lights
sd = bpy.data.lights.new("Sun", 'SUN')
sd.energy = 3.0
sd.color = (1.0, 0.78, 0.5)
sun = bpy.data.objects.new("Sun", sd)
scene.collection.objects.link(sun)
sun.rotation_euler = (math.radians(69), 0, math.radians(-25))
# camera
cd = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cd)
scene.collection.objects.link(co)
co.location = (-27.5, -24.5, 3.4)
d = (Vector((2, 3, 4.5)) - co.location).normalized()
co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = co
bpy.ops.render.render(write_still=True)
n_mesh = sum(1 for o in bpy.data.objects if o.type == 'MESH')
n_img = len([i for i in bpy.data.images if not i.name.startswith("Render")])
print("GLB check: mesh objects:", n_mesh, "images:", n_img)
