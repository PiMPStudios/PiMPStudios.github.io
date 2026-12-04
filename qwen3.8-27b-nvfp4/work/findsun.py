import bpy, math
from mathutils import Vector
bpy.ops.wm.open_mainfile(filepath="garden.blend")
scene = bpy.context.scene
scene.cycles.samples = 4
scene.render.resolution_x = 320
scene.render.resolution_y = 180
for n in scene.world.node_tree.nodes:
    if n.type == 'TEX_SKY':
        n.sun_disc = True
cd = bpy.data.cameras.new("tmp"); co = bpy.data.objects.new("tmp", cd)
scene.collection.objects.link(co)
cd.lens = 8
scene.camera = co
co.location = (0, -35, 6)
dirs = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0), "SW": (-0.7, -0.7), "SSW": (-0.4, -0.9)}
for name, (dx, dy) in dirs.items():
    d = Vector((dx, dy, 0.06)).normalized()
    co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = f"work/t_sun_{name}.png"
    bpy.ops.render.render(write_still=True)
    print("rendered", name)
