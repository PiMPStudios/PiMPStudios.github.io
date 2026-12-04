"""Material factory: procedural texture sets -> glTF-friendly Principled BSDFs.

Every material uses only what the glTF exporter round-trips cleanly:
base colour texture (+alpha), one combined ORM texture driving roughness (G) and
metallic (B), a tangent normal map, and emission factors.  Vertex colours are
used on top of that for large-scale tinting (moss, weathering, ground mix).
"""
import os
import numpy as np
import bpy

from . import textures as T
from . import noise as N

ROOT = None
TEXDIR = None
_IMAGES = {}
_REGISTRY = {}
FORCE = False

# ---------------------------------------------------------------------------


def init(root, force=False):
    global ROOT, TEXDIR, FORCE
    ROOT = root
    TEXDIR = os.path.join(root, "tex")
    os.makedirs(TEXDIR, exist_ok=True)
    FORCE = force


def _img(path, srgb=True):
    key = path
    im = _IMAGES.get(key)
    if im is not None:
        return im
    im = bpy.data.images.load(path, check_existing=True)
    im.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    try:
        im.pack()
    except Exception:
        pass
    im.alpha_mode = 'NONE' if not srgb else 'STRAIGHT'
    _IMAGES[key] = im
    return im


def layer(name, generator, fmt='jpg', **kw):
    _REGISTRY[name] = (generator, fmt, kw)
    return name


def build_textures(progress=None):
    """Generate every registered texture set to disk (cached)."""
    names = list(_REGISTRY.keys())
    for i, name in enumerate(names):
        gen, fmt, kw = _REGISTRY[name]
        stamp = os.path.join(TEXDIR, name + ".stamp")
        out = _set_paths(name)
        if not FORCE and os.path.exists(stamp) and all(os.path.exists(p) for p in out):
            if progress:
                progress(i + 1, len(names), name)
            continue
        d = gen(**kw)
        T.save_layer_set(name, d, TEXDIR, base_fmt=fmt)
        with open(stamp, "w") as f:
            f.write("ok")
        if progress:
            progress(i + 1, len(names), name)
    return True


def _set_paths(name):
    p = []
    for suf in ("_b.jpg", "_b.png", "_n.png", "_orm.png"):
        p.append(os.path.join(TEXDIR, name + suf))
    return p


def _find(name, suffix):
    p = os.path.join(TEXDIR, name + suffix)
    if os.path.exists(p):
        return p
    return None


# ---------------------------------------------------------------------------
# node graph builder
# ---------------------------------------------------------------------------

def pbr(name, base=None, normal=None, orm=None, rough=None, metal=None,
        alpha=False, emissive=None, emis_strength=0.0, double=False,
        transmission=0.0, ior=1.45, base_factor=None, thin=False,
        coat=0.0, sheen=0.0, subsurface=0.0, vcol=0.0, vcol_attr="Col"):
    """Create (or replace) a material named `name`.

    base / normal : texture-set names (strings) or (set, value) tuples
    rough, metal  : scalars or texture-set names
    """
    mat = bpy.data.materials.get(name)
    if mat is not None:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (700, 0)
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (360, 0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tex_nodes = {}

    def tex_node(setname, srgb):
        if setname in tex_nodes:
            return tex_nodes[setname]
        path = _find(setname, "_b.jpg") if srgb else _find(setname, "_n.png")
        if path is None:
            path = _find(setname, "_b.png")
        if path is None:
            return None
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = _img(path, srgb=srgb)
        node.location = (-420, 260 if srgb else -60)
        node.extension = 'REPEAT'
        tex_nodes[setname] = node
        return node

    coord = nt.nodes.new('ShaderNodeTexCoord')
    coord.location = (-760, 0)

    def input_names():
        return [s.name for s in bsdf.inputs]

    ins = input_names()

    # base colour -----------------------------------------------------------
    col_out = None
    if base:
        bsname = base if isinstance(base, str) else base[0]
        node = tex_node(bsname, True)
        if node:
            col_out = node.outputs['Color']
            if alpha:
                nt.links.new(node.outputs['Alpha'], bsdf.inputs['Alpha'])
    elif base_factor:
        c = bsdf.inputs['Base Color'].default_value
        bsdf.inputs['Base Color'].default_value = (*base_factor, 1.0)
        col_out = None
    # vertex-colour tinting (exported as COLOR_0, multiplied by three.js too)
    if vcol > 0:
        att = nt.nodes.new('ShaderNodeVertexColor')
        att.layer_name = vcol_attr
        att.location = (-420, 620)
        if col_out is not None:
            mixn = nt.nodes.new('ShaderNodeMix')
            mixn.data_type = 'RGBA'
            mixn.blend_type = 'MULTIPLY'
            mixn.location = (-60, 420)
            mixn.inputs['Factor'].default_value = vcol
            nt.links.new(col_out, mixn.inputs['A'])
            nt.links.new(att.outputs['Color'], mixn.inputs['B'])
            col_out = mixn.outputs['Result']
        else:
            col_out = att.outputs['Color']
    if col_out is not None:
        nt.links.new(col_out, bsdf.inputs['Base Color'])

    # roughness / metallic / ao --------------------------------------------
    sep = None
    if orm:
        oname = orm if isinstance(orm, str) else orm[0]
        p = _find(oname, "_orm.png")
        if p:
            onode = nt.nodes.new('ShaderNodeTexImage')
            onode.image = _img(p, srgb=False)
            onode.location = (-420, -320)
            onode.extension = 'REPEAT'
            sep = nt.nodes.new('ShaderNodeSeparateColor')
            sep.location = (-120, -320)
            nt.links.new(onode.outputs['Color'], sep.inputs['Color'])
            nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
            nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
            tex_nodes[oname + "_orm"] = onode
    if isinstance(rough, str):
        p = _find(rough, "_orm.png")
        if p and sep is None:
            onode = nt.nodes.new('ShaderNodeTexImage')
            onode.image = _img(p, srgb=False)
            onode.location = (-420, -320)
            sep = nt.nodes.new('ShaderNodeSeparateColor')
            nt.links.new(onode.outputs['Color'], sep.inputs['Color'])
            nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    elif rough is not None and 'Roughness' in ins:
        bsdf.inputs['Roughness'].default_value = rough
    if metal is not None and 'Metallic' in ins and not orm:
        bsdf.inputs['Metallic'].default_value = metal

    # normal ---------------------------------------------------------------
    if normal:
        nname = normal if isinstance(normal, str) else normal[0]
        strength = 1.0 if isinstance(normal, str) else normal[1]
        p = _find(nname, "_n.png")
        if p:
            nnode = nt.nodes.new('ShaderNodeTexImage')
            nnode.image = _img(p, srgb=False)
            nnode.location = (-420, -620)
            nnode.extension = 'REPEAT'
            nm = nt.nodes.new('ShaderNodeNormalMap')
            nm.location = (-120, -620)
            nm.inputs['Strength'].default_value = strength
            nt.links.new(nnode.outputs['Color'], nm.inputs['Color'])
            nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

    # extras ---------------------------------------------------------------
    if emissive is not None:
        if 'Emission Color' in ins:
            bsdf.inputs['Emission Color'].default_value = (*emissive, 1.0)
            bsdf.inputs['Emission Strength'].default_value = emis_strength
    if transmission and 'Transmission Weight' in ins:
        bsdf.inputs['Transmission Weight'].default_value = transmission
    if 'IOR' in ins:
        bsdf.inputs['IOR'].default_value = ior
    if coat and 'Coat Weight' in ins:
        bsdf.inputs['Coat Weight'].default_value = coat
    if sheen and 'Sheen Weight' in ins:
        bsdf.inputs['Sheen Weight'].default_value = sheen
    if subsurface and 'Subsurface Weight' in ins:
        bsdf.inputs['Subsurface Weight'].default_value = subsurface

    # alpha / blending ------------------------------------------------------
    if alpha:
        try:
            mat.blend_method = 'CLIP'
            mat.alpha_threshold = 0.42
        except Exception:
            pass
        try:
            mat.show_transparent_back = False
        except Exception:
            pass
    else:
        try:
            mat.blend_method = 'OPAQUE'
        except Exception:
            pass
    mat.use_backface_culling = not double
    return mat


# ---------------------------------------------------------------------------
# the material set
# ---------------------------------------------------------------------------

def register_all():
    lay = layer
    lay("ground", T.tex_ground, fmt='jpg', w=1024, h=1024)
    lay("pathstone", T.tex_path_gravel, fmt='jpg')
    lay("zensand", T.tex_zen_sand, fmt='jpg')
    lay("gravel", T.tex_gravel_small, fmt='jpg')
    lay("rock", T.tex_rock, fmt='jpg')
    lay("rockmoss", T.tex_rock_mossy, fmt='jpg')
    lay("slab", T.tex_slab, fmt='jpg')
    lay("moss", T.tex_moss, fmt='jpg')
    lay("wood", T.tex_wood, fmt='jpg')
    lay("wooddark", T.tex_wood, fmt='jpg', dark=True)
    lay("lacquer", T.tex_wood, fmt='jpg', painted=True)
    lay("barksakura", T.tex_bark, fmt='jpg', kind='sakura')
    lay("barkpine", T.tex_bark, fmt='jpg', kind='pine')
    lay("barkmaple", T.tex_bark, fmt='jpg', kind='maple')
    lay("bamboo", T.tex_bamboo, fmt='jpg')
    lay("rooftile", T.tex_roof_tile, fmt='jpg')
    lay("plaster", T.tex_plaster, fmt='jpg')
    lay("gold", T.tex_metal, fmt='jpg', kind='gold')
    lay("bronze", T.tex_metal, fmt='jpg', kind='bronze')
    lay("iron", T.tex_metal, fmt='jpg', kind='iron')
    lay("mountain", T.tex_mountain, fmt='jpg')
    lay("water", T.tex_water_normal)
    lay("koi0", T.tex_koi, fmt='jpg', variant=0)
    lay("koi1", T.tex_koi, fmt='jpg', variant=1)
    lay("koi2", T.tex_koi, fmt='jpg', variant=2)
    lay("koi3", T.tex_koi, fmt='jpg', variant=3)
    lay("sakura", T.sprite_blossom_cluster, fmt='png')
    lay("maple", T.sprite_maple_leaf, fmt='png')
    lay("pine", T.sprite_pine_needles, fmt='png')
    lay("bambooleaf", T.sprite_bamboo_leaves, fmt='png')
    lay("grass", T.sprite_grass, fmt='png')
    lay("fern", T.sprite_fern, fmt='png')
    lay("petal", T.sprite_petal, fmt='png')
    lay("lily", T.sprite_lily, fmt='png')
    lay("reed", T.sprite_reed, fmt='png')
    lay("leafball", T.sprite_leaf_ball, fmt='png')


MATERIALS = [
    "M_Ground", "M_PathStone", "M_ZenSand", "M_Gravel", "M_Rock", "M_RockMoss",
    "M_Slab", "M_Moss", "M_Wood", "M_WoodDark", "M_Lacquer", "M_LacquerDark",
    "M_BarkSakura", "M_BarkPine", "M_BarkMaple", "M_Bamboo", "M_RoofTile",
    "M_RoofRidge", "M_Plaster", "M_Paper", "M_Gold", "M_Bronze", "M_Iron",
    "M_Mountain", "M_Water", "M_WetStone", "M_Koi0", "M_Koi1", "M_Koi2",
    "M_Koi3", "M_Sakura", "M_SakuraDeep", "M_Maple", "M_Pine", "M_BambooLeaf",
    "M_Grass", "M_Fern", "M_Petal", "M_Lily", "M_Reed", "M_LeafBall",
    "M_LeafBallDark", "M_Glow", "M_Shadow",
]


def create_all():
    """Create every material (textures must already be built)."""
    pbr("M_Ground", base="ground", normal=("ground", 1.0), orm="ground",
        double=False, vcol=1.0)
    pbr("M_PathStone", base="pathstone", normal=("pathstone", 1.0),
        orm="pathstone", vcol=0.9)
    pbr("M_ZenSand", base="zensand", normal=("zensand", 0.8), orm="zensand")
    pbr("M_Gravel", base="gravel", normal=("gravel", 1.0), orm="gravel")
    pbr("M_Rock", base="rock", normal=("rock", 1.0), orm="rock", vcol=1.0)
    pbr("M_RockMoss", base="rockmoss", normal=("rockmoss", 1.0), orm="rockmoss",
        vcol=0.85)
    pbr("M_Slab", base="slab", normal=("slab", 1.0), orm="slab", vcol=0.9)
    pbr("M_Moss", base="moss", normal=("moss", 1.0), orm="moss", rough=0.95)
    pbr("M_Wood", base="wood", normal=("wood", 0.8), orm="wood", vcol=0.45)
    pbr("M_WoodDark", base="wooddark", normal=("wooddark", 0.8), orm="wooddark",
        vcol=0.45)
    pbr("M_Lacquer", base="lacquer", normal=("lacquer", 0.5), orm="lacquer",
        coat=0.35)
    pbr("M_LacquerDark", base="lacquer", normal=("lacquer", 0.5), orm="lacquer",
        coat=0.3, base_factor=(0.24, 0.05, 0.035))
    pbr("M_BarkSakura", base="barksakura", normal=("barksakura", 1.0), orm="barksakura")
    pbr("M_BarkPine", base="barkpine", normal=("barkpine", 1.0), orm="barkpine")
    pbr("M_BarkMaple", base="barkmaple", normal=("barkmaple", 1.0), orm="barkmaple")
    pbr("M_Bamboo", base="bamboo", normal=("bamboo", 0.7), orm="bamboo", coat=0.2)
    pbr("M_RoofTile", base="rooftile", normal=("rooftile", 1.0), orm="rooftile",
        coat=0.15)
    pbr("M_RoofRidge", base="rooftile", normal=("rooftile", 0.7), orm="rooftile",
        coat=0.25, base_factor=(0.5, 0.5, 0.55))
    pbr("M_Plaster", base="plaster", normal=("plaster", 0.6), orm="plaster")
    pbr("M_Paper", base="plaster", rough=0.65, base_factor=(0.88, 0.85, 0.78))
    pbr("M_Gold", base="gold", normal=("gold", 0.3), orm="gold", metal=1.0,
        rough=0.22)
    pbr("M_Bronze", base="bronze", normal=("bronze", 0.5), orm="bronze",
        metal=1.0, rough=0.4)
    pbr("M_Iron", base="iron", normal=("iron", 0.4), orm="iron", metal=0.9,
        rough=0.5)
    pbr("M_Mountain", base="mountain", normal=("mountain", 0.6), rough=0.95)
    pbr("M_Water", base="water", normal=("water", 1.0), rough=0.045,
        base_factor=(0.045, 0.085, 0.085), transmission=0.65, ior=1.33,
        double=False)
    pbr("M_WetStone", base="rock", normal=("rock", 0.9), rough=0.22,
        base_factor=(0.55, 0.55, 0.55))
    for i in range(4):
        pbr("M_Koi%d" % i, base="koi%d" % i, normal=("koi%d" % i, 0.4),
            rough=0.28, double=True, sheen=0.2)
    # foliage / alpha cards
    pbr("M_Sakura", base="sakura", alpha=True, double=True, rough=0.5,
        sheen=0.25)
    pbr("M_SakuraDeep", base="sakura", alpha=True, double=True, rough=0.55,
        base_factor=(0.85, 0.55, 0.62))
    pbr("M_Maple", base="maple", alpha=True, double=True, rough=0.45, sheen=0.15)
    pbr("M_Pine", base="pine", alpha=True, double=True, rough=0.6)
    pbr("M_BambooLeaf", base="bambooleaf", alpha=True, double=True, rough=0.5)
    pbr("M_Grass", base="grass", alpha=True, double=True, rough=0.65)
    pbr("M_Fern", base="fern", alpha=True, double=True, rough=0.55)
    pbr("M_Petal", base="petal", alpha=True, double=True, rough=0.55,
        sheen=0.3)
    pbr("M_Lily", base="lily", alpha=True, double=True, rough=0.3)
    pbr("M_Reed", base="reed", alpha=True, double=True, rough=0.6)
    pbr("M_LeafBall", base="leafball", alpha=True, double=True, rough=0.7)
    pbr("M_LeafBallDark", base="leafball", alpha=True, double=True, rough=0.75,
        base_factor=(0.42, 0.55, 0.45))
    pbr("M_Glow", base_factor=(1.0, 0.72, 0.32), emissive=(1.0, 0.62, 0.24),
        emis_strength=6.0, rough=0.5)
    pbr("M_Shadow", base_factor=(0.02, 0.02, 0.02), rough=1.0)
    return MATERIALS
