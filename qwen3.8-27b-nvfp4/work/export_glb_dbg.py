"""Bake procedural PBR materials to image textures and export garden.glb.

Loads garden.blend, bakes the hero materials into per-object material copies,
flattens everything else to representative constant PBR values (glTF-safe),
and writes garden.glb. The .blend keeps its full procedural materials.
"""
import bpy, os, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLEND = os.path.join(HERE, "garden.blend")
BAKE_DIR = os.path.join(HERE, "work", "bake")
os.makedirs(BAKE_DIR, exist_ok=True)

t0 = time.time()
bpy.ops.wm.open_mainfile(filepath=BLEND)

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dt in ('METAL', 'OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = dt
            break
        except Exception:
            pass
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
except Exception as e:
    print("GPU setup failed, CPU fallback:", e)
scene.cycles.device = 'GPU' if scene.cycles.device == 'GPU' else 'GPU'
scene.cycles.samples = 8          # few samples enough for albedo/roughness bakes
scene.render.bake.use_pass_direct = False
scene.render.bake.use_pass_indirect = False
scene.render.bake.use_pass_color = True
scene.render.bake.margin = 8

# materials that need a roughness/normal-ish constant once baked
ROUGH = {
    "M_Terrain": 0.95, "M_RoofTile": 0.45, "M_Wood": 0.62, "M_WoodLight": 0.55,
    "M_Stone": 0.85, "M_RockMoss": 0.9, "M_BambooStem": 0.5, "M_Gravel": 0.95,
    "M_Blossom": 0.6, "M_Maple": 0.65, "M_Pine": 0.8, "M_Lily": 0.7,
    "M_ToriiWood": 0.5, "M_BambooLeaf": 0.7,
}

# (object, [material names], image size)
BAKES = [
    ("Terrain", ["M_Terrain"], 2048),
    ("PagodaRoofTiles", ["M_RoofTile"], 2048),
    ("PagodaWalls", ["M_Wood", "M_WoodLight"], 1024),
    ("RocksMoss", ["M_RockMoss"], 1024),
    ("RocksPlain", ["M_Stone"], 1024),
    ("PagodaPlatform", ["M_Stone"], 1024),
    ("GravelZen", ["M_Gravel"], 1024),
    ("BambooStems", ["M_BambooStem"], 1024),
    ("BambooLeaves", ["M_BambooLeaf"], 1024),
    ("SakuraCanopy", ["M_Blossom"], 1024),
    ("MapleFoliage", ["M_Maple"], 1024),
    ("PineFoliage", ["M_Pine"], 1024),
]

objs = {o.name: o for o in bpy.data.objects}


def uv_smart(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
    bpy.ops.object.mode_set(mode='OBJECT')


def ramp_mid_color(mat):
    nt = mat.node_tree
    b = nt.nodes.get("Principled BSDF")
    if not b:
        return (0.5, 0.5, 0.5, 1.0)
    inp = b.inputs["Base Color"]
    if inp.is_linked:
        n = inp.links[0].from_node
        if n.type == 'VALTORGB':
            els = n.color_ramp.elements
            mid = els[len(els) // 2]
            return (mid.color[0], mid.color[1], mid.color[2], 1.0)
        if n.type == 'TEX_IMAGE':
            return (0.5, 0.5, 0.5, 1.0)
    return tuple(inp.default_value)


baked_mats = []
for oname, matnames, size in BAKES:
    ob = objs.get(oname)
    if ob is None:
        print("skip missing object", oname)
        continue
    uv_smart(ob)
    for mn in matnames:
        src = bpy.data.materials.get(mn)
        if src is None:
            print("skip missing material", mn)
            continue
        # single-user copy so shared materials elsewhere stay intact
        m = src.copy()
        m.name = f"B_{mn}_{oname}"
        # find slot on this object
        slot_i = next(i for i, s in enumerate(ob.material_slots)
                      if s.material and s.material.name == mn)
        ob.material_slots[slot_i].material = m
        nt = m.node_tree
        img = bpy.data.images.new(f"bake_{mn}_{oname}", size, size, alpha=True)
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        nt.nodes.active = node
        node.select = True
        # deselect other selected nodes
        for n in nt.nodes:
            n.select = (n is node)
        bpy.ops.object.select_all(action='DESELECT')
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        print(f"baking {oname} / {mn} @ {size} ...")
        print("   DBG active node:", nt.nodes.active.name if nt.nodes.active else None,
              "selected:", [n.name for n in nt.nodes if n.select],
              "active_is_new:", nt.nodes.active is node,
              "node.select:", node.select,
              "obj active:", bpy.context.view_layer.objects.active.name if bpy.context.view_layer.objects.active else None,
              "obj selected:", [o.name for o in bpy.context.selected_objects],
              "mat in slot:", ob.material_slots[slot_i].material.name)
        bpy.ops.object.bake(type='DIFFUSE')
        img.update()
        step = max(1, (size * size * 4) // 20000)
        nz = sum(1 for i in range(0, len(img.pixels), step)
                 if img.pixels[i] > 0.01)
        print(f"  in-memory nonzero sample: {nz} / {len(range(0, len(img.pixels), step))}")
        img.filepath_raw = os.path.join(BAKE_DIR, f"{mn}_{oname}.png")
        img.file_format = 'PNG'
        img.save()
        # rewire: image -> Base Color, constant roughness, kill bump links
        b = nt.nodes.get("Principled BSDF")
        for l in list(b.inputs["Base Color"].links):
            nt.links.remove(l)
        nt.links.new(node.outputs["Color"], b.inputs["Base Color"])
        for sock in ("Normal",):
            for l in list(b.inputs[sock].links):
                nt.links.remove(l)
        b.inputs["Roughness"].default_value = ROUGH.get(mn, 0.7)
        for l in list(b.inputs["Roughness"].links):
            nt.links.remove(l)
        baked_mats.append(m)
    print("  done", oname, f"({time.time()-t0:.0f}s)")

# ---- flatten all remaining materials to glTF-safe constants ----
SPECIAL = {
    # water: keep transmission-ish look via constant
    "M_Water": dict(base=(0.055, 0.10, 0.095, 1), rough=0.04,
                    metal=0.0, alpha=1.0, emit=None),
    "M_Waterfall": dict(base=(0.75, 0.85, 0.88, 1), rough=0.3,
                        metal=0.0, alpha=0.42, emit=None),
    "M_Foam": dict(base=(0.92, 0.96, 0.95, 1), rough=0.5,
                   metal=0.0, alpha=0.55, emit=None),
    "M_Koi": dict(base=(0.85, 0.85, 0.85, 1), rough=0.35,
                  metal=0.0, alpha=1.0, emit=None),   # vertex colors carry paint
    "M_LanternFlame": dict(base=(0.1, 0.05, 0.02, 1), rough=0.6,
                           metal=0.0, alpha=1.0,
                           emit=(2.0, 1.1, 0.35, 1.0), emit_str=14.0),
    "M_Gold": dict(base=(0.72, 0.52, 0.18, 1), rough=0.28,
                   metal=1.0, alpha=1.0, emit=None),
    "M_LacquerBlack": dict(base=(0.03, 0.028, 0.026, 1), rough=0.3,
                           metal=0.0, alpha=1.0, emit=None),
    "M_PaperDark": dict(base=(0.016, 0.013, 0.011, 1), rough=0.9,
                        metal=0.0, alpha=1.0, emit=None),
}

for m in bpy.data.materials:
    if m.name.startswith("B_") or not m.node_tree:
        continue
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    if b is None:
        continue
    if m.name in SPECIAL:
        s = SPECIAL[m.name]
        for l in list(b.inputs["Base Color"].links):
            nt.links.remove(l)
        b.inputs["Base Color"].default_value = s["base"]
        b.inputs["Roughness"].default_value = s["rough"]
        b.inputs["Metallic"].default_value = s["metal"]
        if "Alpha" in b.inputs:
            for l in list(b.inputs["Alpha"].links):
                nt.links.remove(l)
            b.inputs["Alpha"].default_value = s["alpha"]
        if s.get("emit"):
            if "Emission Color" in b.inputs:
                for l in list(b.inputs["Emission Color"].links):
                    nt.links.remove(l)
                b.inputs["Emission Color"].default_value = s["emit"]
            if "Emission Strength" in b.inputs:
                b.inputs["Emission Strength"].default_value = s["emit_str"]
        # blend mode for translucent things
        if s["alpha"] < 1.0:
            m.blend_method = 'BLEND'
        continue
    # koi: keep vertex-color link if present, else flatten
    if m.name == "M_Koi":
        continue
    # generic: flatten to ramp mid
    col = ramp_mid_color(m)
    inp = b.inputs["Base Color"]
    for l in list(inp.links):
        nt.links.remove(l)
    inp.default_value = col
    for l in list(b.inputs["Roughness"].links):
        nt.links.remove(l)
    b.inputs["Roughness"].default_value = ROUGH.get(m.name, 0.8)

# ---- export ----
out = os.path.join(HERE, "garden.glb")
print("exporting GLB ...")
bpy.ops.export_scene.gltf(
    filepath=out,
    export_format='GLB',
    use_selection=False,
    export_apply=True,
    export_materials='EXPORT',
    export_yup=True,
    export_extras=True,
)
print(f"GLB exported: {out} ({os.path.getsize(out)/1e6:.1f} MB) in {time.time()-t0:.0f}s")
