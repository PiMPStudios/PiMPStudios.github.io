"""
generate_garden.py -- build the complete Japanese Pagoda Garden from scratch.

Run:
    blender -b --python generate_garden.py

Outputs:
    garden.blend   editable project (textures packed)
    garden.glb     optimized glTF binary for the web viewer
    garden.glb     (same)
    web/meta.json  build metadata consumed by build_web.py (heightfield etc.)

The heavy procedural modelling lives in garden_kit.py (shared toolkit),
garden_arch.py (architecture) and garden_nature.py (landscape).  Geometry is
batched per material, so the exported scene has ~25 objects and few draw calls.
"""

import bpy
import sys
import os
import math
import json
import base64
import time
import numpy as np
from mathutils import Vector, Euler

TAU = math.tau

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

import garden_kit as kit

try:
    import garden_arch
except Exception as exc:  # during development the module may not exist yet
    garden_arch = None
    print("[main] WARNING: garden_arch unavailable:", exc)

try:
    import garden_nature
except Exception as exc:
    garden_nature = None
    print("[main] WARNING: garden_nature unavailable:", exc)


# ---------------------------------------------------------------------------
# World / lighting for the .blend and high-quality previews
# ---------------------------------------------------------------------------

def build_sky_dome():
    """A self-lit painted sky sphere, visible to camera but excluded from GLB."""
    import bmesh
    r = 420.0
    nu, nv = 80, 48
    verts, faces, uvs = [], [], []
    for j in range(nv + 1):
        lat = math.pi * j / nv
        z = math.cos(lat) * r
        rad = math.sin(lat) * r
        for i in range(nu):
            lon = TAU * i / nu
            verts.append((math.cos(lon) * rad, math.sin(lon) * rad, z))
            uvs.append((i / nu, 1.0 - j / nv))
    for j in range(nv):
        for i in range(nu):
            a = j * nu + i
            b = j * nu + (i + 1) % nu
            c = (j + 1) * nu + (i + 1) % nu
            d = (j + 1) * nu + i
            faces.append((d, c, b, a))  # inward-facing
    me = bpy.data.meshes.new("MESH_skydome")
    me.from_pydata(verts, [], faces)
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    flat = []
    for lo in me.loops:
        vi = lo.vertex_index
        flat.extend(uvs[vi])
    uvl.data.foreach_set("uv", flat)
    mat = bpy.data.materials.new("Sky_Dome")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = kit.load_sky_image()
    if img is not None:
        tex.image = img
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = (0.55, 0.7, 0.85, 1.0)
    em.inputs["Strength"].default_value = 1.1
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    me.materials.append(mat)
    obj = bpy.data.objects.new("SkyDome", me)
    bpy.context.scene.collection.objects.link(obj)
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy",
                 "visible_transmission", "visible_volume_scatter"):
        try:
            setattr(obj, attr, False)
        except Exception:
            pass
    obj.visible_camera = True
    return obj


def setup_world_and_lights():
    scn = bpy.context.scene
    scn.render.engine = "CYCLES"
    try:
        scn.cycles.device = "GPU"
    except Exception:
        pass
    scn.cycles.samples = 96
    scn.cycles.use_denoising = True
    scn.cycles.max_bounces = 6
    scn.cycles.diffuse_bounces = 4
    scn.cycles.glossy_bounces = 3
    scn.cycles.transmission_bounces = 4
    scn.cycles.transparent_max_bounces = 8
    scn.render.resolution_x = 1720
    scn.render.resolution_y = 1080
    scn.render.resolution_percentage = 100
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_depth = "8"
    scn.render.film_transparent = False
    try:
        scn.view_settings.view_transform = "AgX"
        scn.view_settings.look = "AgX - Medium High Contrast"
        scn.view_settings.exposure = 0.72
    except Exception:
        pass

    # modest ambient world; the visible sky is the painted dome, not the world
    world = bpy.data.worlds.new("Garden_Ambient")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.42, 0.52, 0.64, 1.0)
    bg.inputs["Strength"].default_value = 0.40
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scn.world = world

    # warm late-afternoon key light
    sd = bpy.data.lights.new("Sun_Key", "SUN")
    sd.energy = 7.0
    sd.angle = math.radians(2.6)
    sd.color = (1.0, 0.80, 0.56)
    sun = bpy.data.objects.new("Sun_Key", sd)
    scn.collection.objects.link(sun)
    sun_dir = Vector((0.10, 0.86, -0.50)).normalized()
    sun.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()

    # soft warm bounce from the west (camera-left)
    ad = bpy.data.lights.new("Bounce_Warm", "AREA")
    ad.energy = 750.0
    ad.shape = "DISK"
    ad.size = 14.0
    ad.color = (1.0, 0.75, 0.52)
    area = bpy.data.objects.new("Bounce_Warm", ad)
    scn.collection.objects.link(area)
    area.location = (-24.0, 18.0, 12.0)
    d = Vector((0, 0, 8)) - Vector(area.location)
    area.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    # cool fill from the south-east
    ad2 = bpy.data.lights.new("Bounce_Cool", "AREA")
    ad2.energy = 480.0
    ad2.shape = "DISK"
    ad2.size = 12.0
    ad2.color = (0.70, 0.80, 1.0)
    area2 = bpy.data.objects.new("Bounce_Cool", ad2)
    scn.collection.objects.link(area2)
    area2.location = (25.0, -24.0, 16.0)
    d2 = Vector((0, 0, 8)) - Vector(area2.location)
    area2.rotation_euler = d2.to_track_quat("-Z", "Y").to_euler()

    # hero camera: symmetrical south approach, torii in the foreground
    cd = bpy.data.cameras.new("Camera_Hero")
    cd.lens = 45.0
    cd.sensor_width = 36.0
    cam = bpy.data.objects.new("Camera_Hero", cd)
    scn.collection.objects.link(cam)
    cam.location = (4.0, -63.0, 10.2)
    target = Vector((0.0, -5.0, 6.9))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scn.camera = cam

    for name, loc, tgt, lens in [
        ("Camera_Pagoda", (8.6, -11.8, 4.2), (0, 0, 8.6), 52.0),
        ("Camera_Pond", (-8.6, -17.4, 3.9), (-19.0, -3.0, 1.2), 45.0),
        ("Camera_Aerial", (38.0, -38.0, 28.0), (0, 0, 4.0), 38.0),
        ("Camera_Torii", (2.0, -47.0, 4.4), (0.0, -26.0, 5.4), 55.0),
        ("Camera_Zen", (9.6, 14.2, 4.6), (21.0, 3.6, 0.9), 42.0),
    ]:
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.sensor_width = 36.0
        c = bpy.data.objects.new(name, cd)
        scn.collection.objects.link(c)
        c.location = loc
        c.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return scn


def organize_and_stats():
    scn = bpy.context.scene
    coll = bpy.data.collections.new("Garden_Geometry")
    scn.collection.children.link(coll)
    tris = 0
    verts = 0
    n_obj = 0
    for obj in list(scn.collection.objects):
        if obj.type == "MESH":
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
            coll.objects.link(obj)
            n_obj += 1
            me = obj.data
            me.calc_loop_triangles()
            tris += len(me.loop_triangles)
            verts += len(me.vertices)
    print(f"[main] objects={n_obj} verts={verts:,} tris={tris:,}")
    return tris, verts


def export_glb(path):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name != "SkyDome":
            obj.select_set(True)
    try:
        bpy.context.view_layer.objects.active = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    except Exception:
        pass
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_vertex_color="MATERIAL",
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_cameras=False,
        export_lights=False,
        export_extras=True,
        export_animations=False,
        export_morph=False,
        export_optimize_animation_size=False,
        export_draco_mesh_compression_enable=False,
        export_meshopt_compression_enable=True,
        export_use_gltfpack=False,
    )
    print("[main] exported", path, os.path.getsize(path) / 1e6, "MB")


def write_web_meta():
    """Heightfield + layout data for the walking mode and JS animation."""
    os.makedirs(os.path.join(BASE, "web"), exist_ok=True)
    N = 128
    lo, hi = -92.0, 92.0
    heights = np.zeros((N, N), dtype=np.int16)
    for j in range(N):
        y = lo + (hi - lo) * (j + 0.5) / N
        for i in range(N):
            x = lo + (hi - lo) * (i + 0.5) / N
            heights[j, i] = int(round(kit.ground_height(x, y) * 100.0))
    meta = {
        "water": kit.WATER_Z,
        "pond": list(kit.POND_C),
        "pagoda": [0.0, 0.0],
        "torii": list(kit.LAYOUT["torii"]),
        "bridge": [[*kit.LAYOUT["bridge"][0]], [*kit.LAYOUT["bridge"][1]]],
        "waterfall": list(kit.LAYOUT["waterfall"]),
        "zen": list(kit.LAYOUT["zen"]),
        "cherry": [list(p) for p in kit.LAYOUT["cherry"]],
        "maple": [list(p) for p in kit.LAYOUT["maple"]],
        "pine": [list(p) for p in kit.LAYOUT["pine"]],
        "lanterns": [[a, b] for (a, b, _c) in kit.LAYOUT["lanterns"]],
        "heightmap": {
            "n": N, "lo": lo, "hi": hi,
            "data": base64.b64encode(heights.tobytes()).decode("ascii"),
        },
    }
    path = os.path.join(BASE, "web", "meta.json")
    with open(path, "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("[main] wrote", path, os.path.getsize(path) / 1e3, "KB")


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.unit_settings.system = "METRIC"
    scn.unit_settings.scale_length = 1.0
    kit.init()

    print("[main] building terrain")
    kit.build_terrain()
    if garden_arch is not None:
        print("[main] building architecture")
        garden_arch.build(kit)
    if garden_nature is not None:
        print("[main] building landscape")
        garden_nature.build(kit)
    print("[main] building water")
    kit.build_water()
    print("[main] finalizing meshes")
    kit.finalize()

    setup_world_and_lights()
    tris, verts = organize_and_stats()
    sky_dome = build_sky_dome()

    # distant scenery is a matte painting: visible to camera, but it must not
    # block sunlight / sky ambient or cast giant mountain shadows on the garden
    far = bpy.data.objects.get("GEO_distant")
    if far is not None:
        for attr in ("visible_shadow", "visible_diffuse", "visible_glossy",
                     "visible_transmission", "visible_volume_scatter"):
            try:
                setattr(far, attr, False)
            except Exception:
                pass
    # cards are alpha cutouts; keep their cutout shadows in Cycles
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name.startswith("GEO_"):
            obj.visible_shadow = obj.name != "GEO_distant"

    # pack textures so the .blend is standalone
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print("[main] pack warning:", exc)

    blend_path = os.path.join(BASE, "garden.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print("[main] saved", blend_path)

    export_glb(os.path.join(BASE, "garden.glb"))
    write_web_meta()
    print(f"[main] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
