#!/usr/bin/env python3
"""
Japanese Pagoda Garden — procedural environment generator.
Runs headless inside Blender 5.x:  blender --background --python generate_garden.py

Builds the full scene (terrain, five-story pagoda, trees, pond, props, lighting),
with physically-based procedural materials, and saves garden.blend.

All randomness is seeded so the build is reproducible.
"""
import bpy
import bmesh
import math
import random
import os
import sys
import time
import numpy as np
from mathutils import Vector, Matrix, Euler

SEED = 20261127
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUT_DIR, "garden.blend")

# ----------------------------------------------------------------------------- utils
def sstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)

def lerp(a, b, t):
    return a + (b - a) * t

def fbm(pt, octaves=3, lac=2.1, gain=0.52):
    """fractal brownian motion via mathutils.noise, returns ~[-1,1]"""
    from mathutils import noise
    p = Vector(pt)
    amp = 1.0
    freq = 1.0
    tot = 0.0
    norm = 0.0
    for i in range(octaves):
        off = Vector((i * 37.7, i * 17.3, i * 5.9))
        tot += amp * noise.noise(p * freq + off)
        norm += amp
        amp *= gain
        freq *= lac
    return tot / norm

class MeshBuilder:
    """Collects verts/faces in numpy-ish lists, with matrix transforms."""
    def __init__(self):
        self.verts = []
        self.faces = []

    def add(self, verts, faces, mat=None):
        """verts: list of (x,y,z) or Matrix; faces: list of index tuples (local)."""
        base = len(self.verts)
        v2 = []
        for v in verts:
            if isinstance(v, Matrix):
                v2.append(tuple(v.to_3d()))
            else:
                v2.append(tuple(v))
        self.verts.extend(v2)
        for f in faces:
            self.faces.append(tuple(i + base for i in f))

    def add_m(self, verts, faces, m):
        base = len(self.verts)
        for v in verts:
            self.verts.append(tuple((m @ Vector(v)).to_3d()))
        for f in faces:
            self.faces.append(tuple(i + base for i in f))

    def merge(self, other, m=None):
        if m is None:
            self.add(other.verts, other.faces)
        else:
            self.add_m(other.verts, other.faces, m)

def make_obj(name, verts, faces, col=None, mat=None, smooth=False, uv=None,
             color_attr=None, color_values=None):
    """Create mesh object from vertex/face lists.
    uv: list of (u,v) per vertex (optional).
    color_attr: str name, color_values: list of (r,g,b) per vertex.
    """
    if len(verts) == 0:
        return None
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.validate()
    me.update()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        for i, (u, v) in enumerate(uv):
            layer.data[i].uv = (u, v)
    if color_attr is not None and color_values is not None:
        ca = me.color_attributes.new(name=color_attr, type="FLOAT_COLOR", domain="POINT")
        for i, c in enumerate(color_values):
            c = tuple(c) + (1.0,) if len(c) == 3 else c
            ca.data[i].color = c
    ob = bpy.data.objects.new(name, me)
    target = col if col is not None else bpy.context.scene.collection
    target.objects.link(ob)
    if mat is not None:
        ob.data.materials.append(mat)
    return ob

def join(objs, name):
    """Join list of objects into one (keeps first material order)."""
    if not objs:
        return None
    objs = [o for o in objs if o is not None]
    if len(objs) == 1:
        objs[0].name = name
        return objs[0]
    with bpy.context.temp_override(active_object=objs[0],
                                   selected_objects=objs,
                                   selected_editable_objects=objs):
        bpy.ops.object.join()
    objs[0].name = name
    objs[0].data.name = name
    return objs[0]

def cyl_profile(r0, r1, h, seg=12, cap=True):
    """cylinder from z=0 (r0) to z=h (r1); returns verts, faces (z-up, centered x/y)."""
    verts = []
    faces = []
    for i in range(2):
        r = r0 if i == 0 else r1
        z = 0.0 if i == 0 else h
        for s in range(seg):
            a = 2 * math.pi * s / seg
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for s in range(seg):
        a0, a1 = s, (s + 1) % seg
        faces.append((a0, a0 + seg, a1 + seg, a1))
    if cap:
        cb = len(verts)
        verts.append((0, 0, 0))
        for s in range(seg):
            faces.append((cb, a1, a0)) if False else faces.append((cb, (s + 1) % seg, s))
        ct = len(verts)
        verts.append((0, 0, h))
        for s in range(seg):
            faces.append((ct, s, (s + 1) % seg + seg))
    return verts, faces

def box_verts(hx, hy, hz, z0=0.0, cx=0.0, cy=0.0):
    """axis aligned box, base at z0, centered (cx, cy)."""
    v = [
        (cx - hx, cy - hy, z0), (cx + hx, cy - hy, z0),
        (cx + hx, cy + hy, z0), (cx - hx, cy + hy, z0),
        (cx - hx, cy - hy, z0 + hz), (cx + hx, cy - hy, z0 + hz),
        (cx + hx, cy + hy, z0 + hz), (cx - hx, cy + hy, z0 + hz),
    ]
    f = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2),
         (2, 6, 7, 3), (3, 7, 4, 0)]
    return v, f

def ico_displaced(r, subdiv, scale=(1, 1, 1), fbm_pts=(), detail=0.0, seed_off=0.0,
                  min_r=0.0):
    """create displaced icosphere verts/faces (organic blob / rock)."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=r)
    for v in bm.verts:
        d = fbm((v.co.x + seed_off, v.co.y + seed_off * 1.3, v.co.z + seed_off * 0.7),
                octaves=3, lac=2.2, gain=0.55) * detail
        v.co += v.co.normalized() * d
        if min_r and v.co.length < min_r * r:
            v.co.normalize() * (min_r * r)
    verts = [tuple(v.co * Vector(scale)) for v in bm.verts]
    faces = [tuple(v.index for v in p.verts) for p in bm.faces]
    bm.free()
    return verts, faces

# ----------------------------------------------------------------------------- collections
def new_col(name, parent=None):
    parent = parent or bpy.context.scene.collection
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block_list in (bpy.data.meshes, bpy.data.materials, bpy.data.curves,
                       bpy.data.images, bpy.data.lights, bpy.data.cameras,
                       bpy.data.collections, bpy.data.worlds):
        for b in list(block_list):
            block_list.remove(b)
    sc = bpy.context.scene.collection

# ----------------------------------------------------------------------------- materials
MAT = {}

def _bsdf(mat):
    return mat.node_tree.nodes.get("Principled BSDF")

def _tex_node(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n

def _link(nt, a, b, out=0, inp=0):
    nt.links.new(a.outputs[out], b.inputs[inp])

def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    MAT[name] = m
    return m

def simple_mat(name, color, rough=0.5, metal=0.0, coat=0.0, alpha=1.0,
               emit=None, emit_str=0.0, blend=None):
    m = new_mat(name)
    b = _bsdf(m)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.12
    if alpha < 1.0:
        b.inputs["Alpha"].default_value = alpha
        m.blend_method = "BLEND" if blend is None else blend
        if blend is None:
            m.blend_method = "BLEND"
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_str
    return m

def _obj_texcoord(mat):
    nt = mat.node_tree
    tc = _tex_node(nt, "ShaderNodeTexCoord")
    return tc

def _noise(mat, scale, detail=4.0, roughness=0.55):
    nt = mat.node_tree
    tc = _obj_texcoord(mat)
    n = _tex_node(nt, "ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = roughness
    _link(nt, tc, n, 3, 0)
    return n

def _ramp(mat, stops):
    """stops: list of (pos, (r,g,b))"""
    nt = mat.node_tree
    r = _tex_node(nt, "ShaderNodeValToRGB")
    els = r.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    while len(els) > len(stops):
        els.remove(els[-1])
    for i, (pos, c) in enumerate(stops):
        els[i].position = pos
        els[i].color = (*c, 1)
    return r

def _bump(mat, strength, dist=0.0, tex=None):
    nt = mat.node_tree
    b = _tex_node(nt, "ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = dist
    if tex is not None:
        _link(nt, tex, b, 0, "Height")
    _link(nt, b, _bsdf(mat), 0, "Normal")
    return b

def build_materials():
    # ---- terrain (grass / dirt mix, driven by 'Dirt' point color) ----
    m = new_mat("M_Terrain")
    b = _bsdf(m)
    n1 = _noise(m, 0.06, 4.0, 0.55)
    r1 = _ramp(m, [(0.32, (0.065, 0.135, 0.042)), (0.55, (0.09, 0.155, 0.048)),
                   (0.78, (0.14, 0.165, 0.052))])
    _link(m.node_tree, n1, r1, 0, 0)
    attr = _tex_node(m.node_tree, "ShaderNodeAttribute")
    attr.attribute_name = "Dirt"
    dirt_n = _noise(m, 0.35, 3.0, 0.5)
    mixd = m.node_tree.nodes.new("ShaderNodeMath")
    mixd.operation = "MULTIPLY_ADD"
    _link(m.node_tree, dirt_n, mixd, 0, 0)
    mixd.inputs[1].default_value = 0.35
    mixd.inputs[2].default_value = 0.0
    addd = m.node_tree.nodes.new("ShaderNodeMath")
    addd.operation = "MAXIMUM"
    _link(m.node_tree, attr, addd, 0, 0)
    _link(m.node_tree, mixd, addd, 0, 1)
    mix1 = m.node_tree.nodes.new("ShaderNodeMix")
    mix1.data_type = "RGBA"
    _link(m.node_tree, r1, mix1, 0, 6)  # color A
    mix1.inputs[7].default_value = (0.185, 0.13, 0.075, 1)  # color B
    _link(m.node_tree, addd, mix1, 0, 0)  # factor
    _link(m.node_tree, mix1, b, 2, "Base Color")  # color result
    b.inputs["Roughness"].default_value = 0.94
    n2 = _noise(m, 60.0, 5.0, 0.5)
    _bump(m, 0.10, 0.02, n2)
    n3 = _noise(m, 250.0, 3.0, 0.5)
    b2 = _tex_node(m.node_tree, "ShaderNodeBump")
    b2.inputs["Strength"].default_value = 0.05
    _link(m.node_tree, n3, b2, 0, "Height")
    b2_ = _bump(m, 0.0, 0.0)
    m.node_tree.links.new(b2.outputs[0], b2_.inputs["Normal"])
    m.node_tree.links.new(b2_.outputs[0], b.inputs["Normal"])

    # ---- weathered stone ----
    m = new_mat("M_Stone")
    b = _bsdf(m)
    oi = _tex_node(m.node_tree, "ShaderNodeObjectInfo")
    n1 = _noise(m, 0.42, 5.0, 0.5)
    r1 = _ramp(m, [(0.30, (0.105, 0.102, 0.10)), (0.5, (0.195, 0.19, 0.18)),
                   (0.72, (0.255, 0.247, 0.235))])
    _link(m.node_tree, n1, r1, 0, 0)
    _link(m.node_tree, r1, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.86
    n2 = _noise(m, 28.0, 5.0, 0.55)
    _bump(m, 0.16, 0.03, n2)
    n3 = _noise(m, 220.0, 3.0, 0.5)
    bb = _tex_node(m.node_tree, "ShaderNodeBump")
    bb.inputs["Strength"].default_value = 0.05
    m.node_tree.links.new(n3.outputs[0], bb.inputs["Height"])
    m.node_tree.links.new(bb.outputs[0], _bump(m, 0.0, 0.0).inputs["Normal"])

    # ---- mossy rock (stone + moss by upness & noise) ----
    m = new_mat("M_RockMoss")
    b = _bsdf(m)
    n1 = _noise(m, 0.5, 5.0, 0.5)
    r1 = _ramp(m, [(0.3, (0.095, 0.093, 0.09)), (0.55, (0.18, 0.177, 0.17)),
                   (0.8, (0.235, 0.228, 0.215))])
    _link(m.node_tree, n1, r1, 0, 0)
    geo = _tex_node(m.node_tree, "ShaderNodeNewGeometry")
    sep = _tex_node(m.node_tree, "ShaderNodeSeparateXYZ")
    _link(m.node_tree, geo, sep, 0, 0)
    up = m.node_tree.nodes.new("ShaderNodeMapRange")
    up.inputs["From Min"].default_value = 0.35
    up.inputs["From Max"].default_value = 0.85
    _link(m.node_tree, sep, up, "Z", "Value")
    mn = _noise(m, 0.30, 4.5, 0.55)
    mr = _ramp(m, [(0.42, (0, 0, 0)), (0.62, (1, 1, 1))])
    _link(m.node_tree, mn, mr, 0, 0)
    mmul = m.node_tree.nodes.new("ShaderNodeMath")
    mmul.operation = "MULTIPLY"
    _link(m.node_tree, up, mmul, 0, 0)
    _link(m.node_tree, mr, mmul, 0, 1)
    oss = _tex_node(m.node_tree, "ShaderNodeObjectInfo")
    mvar = m.node_tree.nodes.new("ShaderNodeMath")
    mvar.operation = "MULTIPLY_ADD"
    _link(m.node_tree, oss, mvar, "Random", 0)
    mvar.inputs[1].default_value = 0.35
    mvar.inputs[2].default_value = 0.35
    madd = m.node_tree.nodes.new("ShaderNodeMath")
    madd.operation = "MAXIMUM"
    _link(m.node_tree, mmul, madd, 0, 0)
    _link(m.node_tree, mvar, madd, 0, 1)
    mosscol = m.node_tree.nodes.new("ShaderNodeMix")
    mosscol.data_type = "RGBA"
    mosscol.inputs[6].default_value = (0.062, 0.128, 0.038, 1)
    mosscol.inputs[7].default_value = (0.115, 0.19, 0.06, 1)
    mn2 = _noise(m, 1.6, 3.0, 0.5)
    mr2 = _ramp(m, [(0.35, (0, 0, 0)), (0.7, (1, 1, 1))])
    _link(m.node_tree, mn2, mr2, 0, 0)
    _link(m.node_tree, mr2, mosscol, 0, 0)
    mixm = m.node_tree.nodes.new("ShaderNodeMix")
    mixm.data_type = "RGBA"
    _link(m.node_tree, r1, mixm, 0, 6)
    _link(m.node_tree, mosscol, mixm, 2, 7)
    _link(m.node_tree, madd, mixm, 0, 0)
    _link(m.node_tree, mixm, b, 2, "Base Color")
    b.inputs["Roughness"].default_value = 0.9
    n2 = _noise(m, 26.0, 5.0, 0.55)
    _bump(m, 0.22, 0.04, n2)

    # ---- vermilion lacquer ----
    m = new_mat("M_Vermilion")
    b = _bsdf(m)
    n1 = _noise(m, 1.4, 3.0, 0.5)
    vr = _ramp(m, [(0.25, (0.435, 0.055, 0.034)), (0.6, (0.55, 0.09, 0.046)),
                   (0.85, (0.6, 0.115, 0.055))])
    _link(m.node_tree, n1, vr, 0, 0)
    _link(m.node_tree, vr, b, 0, "Base Color")
    rr = m.node_tree.nodes.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.22
    rr.inputs["To Max"].default_value = 0.4
    _link(m.node_tree, n1, rr, 0, 0)
    _link(m.node_tree, rr, b, 0, "Roughness")
    b.inputs["Coat Weight"].default_value = 0.55
    b.inputs["Coat Roughness"].default_value = 0.14

    # ---- wood (grain) ----
    def _wood(name, c1, c2, rough, coat=0.0, wave_scale=2.4, warp=3.2):
        m = new_mat(name)
        b = _bsdf(m)
        tc = _obj_texcoord(m)
        wav = _tex_node(m.node_tree, "ShaderNodeTexWave")
        wav.wave_type = "BANDS"
        wav.bands_direction = "Y"
        wav.inputs["Scale"].default_value = wave_scale
        wav.inputs["Distortion"].default_value = warp
        wav.inputs["Detail"].default_value = 2.5
        _link(m.node_tree, tc, wav, 3, 0)
        wr = _ramp(m, [(0.28, c1), (0.52, c2), (0.75, c1)])
        _link(m.node_tree, wav, wr, 0, 0)
        n1 = _noise(m, 0.9, 3.0, 0.5)
        mixv = m.node_tree.nodes.new("ShaderNodeMix")
        mixv.data_type = "RGBA"
        mixv.inputs[7].default_value = (c2[0] * 0.8, c2[1] * 0.8, c2[2] * 0.8, 1)
        _link(m.node_tree, wr, mixv, 0, 6)
        nrm = _ramp(m, [(0.3, (0, 0, 0)), (0.8, (0.25, 0.25, 0.25))])
        _link(m.node_tree, n1, nrm, 0, 0)
        _link(m.node_tree, nrm, mixv, 0, 0)
        _link(m.node_tree, mixv, b, 2, "Base Color")
        b.inputs["Roughness"].default_value = rough
        if coat:
            b.inputs["Coat Weight"].default_value = coat
        _bump(m, 0.06, 0.01, wav)
        return m
    _wood("M_Wood", (0.155, 0.092, 0.048), (0.098, 0.058, 0.03), 0.55)
    _wood("M_WoodLight", (0.295, 0.205, 0.125), (0.2, 0.14, 0.082), 0.5)
    _wood("M_Fence", (0.095, 0.075, 0.055), (0.058, 0.045, 0.032), 0.85)

    # ---- bark ----
    m = new_mat("M_Bark")
    b = _bsdf(m)
    tc = _obj_texcoord(m)
    wav = _tex_node(m.node_tree, "ShaderNodeTexWave")
    wav.wave_type = "BANDS"
    wav.bands_direction = "Z"
    wav.inputs["Scale"].default_value = 1.6
    wav.inputs["Distortion"].default_value = 4.5
    wav.inputs["Detail"].default_value = 3.0
    _link(m.node_tree, tc, wav, 3, 0)
    wr = _ramp(m, [(0.25, (0.075, 0.052, 0.036)), (0.6, (0.105, 0.075, 0.05)),
                   (0.85, (0.065, 0.045, 0.03))])
    _link(m.node_tree, wav, wr, 0, 0)
    _link(m.node_tree, wr, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.92
    _bump(m, 0.18, 0.03, wav)

    # ---- roof ceramic ----
    m = new_mat("M_RoofTile")
    b = _bsdf(m)
    n1 = _noise(m, 1.8, 4.0, 0.5)
    r1 = _ramp(m, [(0.3, (0.038, 0.043, 0.052)), (0.5, (0.065, 0.072, 0.084)),
                   (0.72, (0.095, 0.102, 0.116))])
    _link(m.node_tree, n1, r1, 0, 0)
    _link(m.node_tree, r1, b, 0, "Base Color")
    n2 = _noise(m, 7.0, 3.0, 0.5)
    rr = m.node_tree.nodes.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.34
    rr.inputs["To Max"].default_value = 0.52
    _link(m.node_tree, n2, rr, 0, 0)
    _link(m.node_tree, rr, b, 0, "Roughness")
    n3 = _noise(m, 130.0, 3.0, 0.5)
    _bump(m, 0.06, 0.008, n3)

    # ---- gravel ----
    m = new_mat("M_Gravel")
    b = _bsdf(m)
    tc = _obj_texcoord(m)
    vor = _tex_node(m.node_tree, "ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 260.0
    _link(m.node_tree, tc, vor, 3, 0)
    gr = _ramp(m, [(0.2, (0.185, 0.175, 0.155)), (0.5, (0.26, 0.245, 0.22)),
                   (0.8, (0.315, 0.30, 0.27))])
    _link(m.node_tree, vor, gr, 1, 0)
    _link(m.node_tree, gr, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.95
    _bump(m, 0.35, 0.01, vor)

    # ---- foliage families ----
    def _leaf(name, c1, c2, rough, ss=0.0, sheen=0.0):
        m = new_mat(name)
        b = _bsdf(m)
        n1 = _noise(m, 0.55, 3.5, 0.5)
        lr = _ramp(m, [(0.3, c1), (0.7, c2)])
        _link(m.node_tree, n1, lr, 0, 0)
        _link(m.node_tree, lr, b, 0, "Base Color")
        b.inputs["Roughness"].default_value = rough
        if ss:
            b.inputs["Subsurface Weight"].default_value = ss
            b.inputs["Subsurface Radius"].default_value = (0.12, 0.06, 0.04)
            b.inputs["Subsurface Scale"].default_value = 0.05
        if sheen:
            b.inputs["Sheen Weight"].default_value = sheen
        n2 = _noise(m, 9.0, 3.0, 0.5)
        _bump(m, 0.10, 0.01, n2)
        return m
    _leaf("M_Blossom", (0.85, 0.48, 0.60), (0.96, 0.78, 0.84), 0.55, ss=0.10, sheen=0.15)
    _leaf("M_Maple", (0.30, 0.038, 0.03), (0.55, 0.10, 0.045), 0.5, ss=0.08)
    _leaf("M_Pine", (0.026, 0.065, 0.03), (0.05, 0.10, 0.045), 0.7)
    _leaf("M_Foliage", (0.055, 0.115, 0.033), (0.10, 0.165, 0.05), 0.8, sheen=0.1)
    _leaf("M_Lily", (0.09, 0.185, 0.048), (0.14, 0.24, 0.07), 0.35)

    # ---- bamboo stem ----
    m = new_mat("M_BambooStem")
    b = _bsdf(m)
    n1 = _noise(m, 0.8, 3.0, 0.5)
    br = _ramp(m, [(0.3, (0.16, 0.26, 0.055)), (0.7, (0.27, 0.37, 0.10))])
    _link(m.node_tree, n1, br, 0, 0)
    _link(m.node_tree, br, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.38
    b.inputs["Coat Weight"].default_value = 0.3
    n2 = _noise(m, 40.0, 2.0, 0.5)
    _bump(m, 0.05, 0.004, n2)

    m = new_mat("M_BambooLeaf")
    b = _bsdf(m)
    n1 = _noise(m, 1.2, 2.0, 0.5)
    bl = _ramp(m, [(0.35, (0.055, 0.125, 0.04)), (0.7, (0.10, 0.19, 0.06))])
    _link(m.node_tree, n1, bl, 0, 0)
    _link(m.node_tree, bl, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.55
    b.inputs["Subsurface Weight"].default_value = 0.06

    # ---- water ----
    m = new_mat("M_Water")
    b = _bsdf(m)
    b.inputs["Base Color"].default_value = (0.52, 0.66, 0.63, 1)
    b.inputs["Roughness"].default_value = 0.03
    b.inputs["Transmission Weight"].default_value = 1.0
    b.inputs["IOR"].default_value = 1.333
    n1 = _noise(m, 6.0, 4.0, 0.5)
    _bump(m, 0.035, 0.01, n1)

    m = new_mat("M_Waterfall")
    b = _bsdf(m)
    b.inputs["Base Color"].default_value = (0.82, 0.88, 0.9, 1)
    b.inputs["Roughness"].default_value = 0.14
    b.inputs["Transmission Weight"].default_value = 0.5
    b.inputs["Alpha"].default_value = 0.6
    m.blend_method = "BLEND"
    b.inputs["IOR"].default_value = 1.33
    tc = _obj_texcoord(m)
    mp = _tex_node(m.node_tree, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.2, 1.2, 0.12)
    _link(m.node_tree, tc, mp, 3, 0)
    st = _tex_node(m.node_tree, "ShaderNodeTexNoise")
    st.inputs["Scale"].default_value = 5.0
    st.inputs["Detail"].default_value = 5.0
    _link(m.node_tree, mp, st, 0, 0)
    sb = _tex_node(m.node_tree, "ShaderNodeBump")
    sb.inputs["Strength"].default_value = 0.4
    _link(m.node_tree, st, sb, 0, "Height")
    _link(m.node_tree, sb, b, 0, "Normal")

    m = new_mat("M_Foam")
    b = _bsdf(m)
    b.inputs["Base Color"].default_value = (0.9, 0.94, 0.95, 1)
    b.inputs["Roughness"].default_value = 0.25
    b.inputs["Alpha"].default_value = 0.5
    m.blend_method = "BLEND"
    n1 = _noise(m, 9.0, 4.0, 0.5)
    ar = _ramp(m, [(0.35, (0, 0, 0)), (0.65, (1, 1, 1))])
    _link(m.node_tree, n1, ar, 0, 0)
    _link(m.node_tree, ar, b, 0, "Alpha")

    # ---- koi (vertex painted in .blend) ----
    m = new_mat("M_Koi")
    b = _bsdf(m)
    attr = _tex_node(m.node_tree, "ShaderNodeAttribute")
    attr.attribute_name = "KoiPaint"
    _link(m.node_tree, attr, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.3
    b.inputs["Sheen Weight"].default_value = 0.35
    n1 = _noise(m, 60.0, 2.0, 0.5)
    _bump(m, 0.03, 0.003, n1)

    m = new_mat("M_KoiFin")
    b = _bsdf(m)
    attr = _tex_node(m.node_tree, "ShaderNodeAttribute")
    attr.attribute_name = "KoiPaint"
    _link(m.node_tree, attr, b, 0, "Base Color")
    b.inputs["Roughness"].default_value = 0.4
    b.inputs["Alpha"].default_value = 0.85
    m.blend_method = "BLEND"

    # ---- petals (uses generated image) ----
    m = new_mat("M_Petal")
    b = _bsdf(m)
    img = bpy.data.images.get("petal.tex")
    nt = m.node_tree
    it = nt.nodes.new("ShaderNodeTexImage")
    it.image = img
    it.image.colorspace_settings.name = "sRGB"
    tc = _obj_texcoord(m)
    _link(nt, tc, it, 3, 0)
    _link(nt, it, b, 0, "Base Color")
    _link(nt, it, b, 0, "Alpha")
    b.inputs["Roughness"].default_value = 0.5
    m.blend_method = "BLEND"

    # ---- misc constants ----
    simple_mat("M_Gold", (0.84, 0.58, 0.20), rough=0.26, metal=1.0, coat=0.4)
    simple_mat("M_Flame", (0.35, 0.18, 0.06), rough=0.4,
               emit=(1.0, 0.52, 0.16), emit_str=5.0)
    simple_mat("M_PaperDark", (0.016, 0.013, 0.011), rough=0.9)
    simple_mat("M_LacquerBlack", (0.028, 0.026, 0.024), rough=0.3, coat=0.5)
    simple_mat("M_Distant", (0.042, 0.082, 0.058), rough=1.0)
    simple_mat("M_DistantFar", (0.055, 0.09, 0.085), rough=1.0)
    simple_mat("M_LilyFlower", (0.95, 0.9, 0.92), rough=0.4)
    return MAT

# ----------------------------------------------------------------------------- textures (procedural pixel-gen)
def make_petal_image():
    """128x128 RGBA: single cherry blossom petal on transparent bg."""
    N = 128
    img = bpy.data.images.get("petal.tex")
    if img:
        bpy.data.images.remove(img)
    img = bpy.data.images.new("petal.tex", N, N, alpha=True)
    px = np.zeros((N, N, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:N, 0:N]
    u = (xx / N) * 2 - 1
    v = (yy / N) * 2 - 1
    s = (v + 1) / 2  # 0 tip (down) .. 1 base (up)
    off = 0.05 * s
    width = 0.5 * (np.sin(np.pi * np.clip(s, 0, 1) ** 0.72)) ** 0.85
    width = np.clip(width, 0, 0.55)
    d = np.abs(u - off)
    mask = (d < width).astype(np.float32)
    feather = 0.12
    mask = np.clip((width - d) / feather + 0.5, 0, 1)
    # petal tip notch
    notch = (s < 0.14) & (np.abs(u - off) < 0.055)
    mask[notch] *= 0.15
    base_pink = np.array([0.93, 0.58, 0.68])
    tip_pink = np.array([0.995, 0.88, 0.915])
    col = base_pink[None, None, :] * (1 - s[..., None]) + tip_pink[None, None, :] * s[..., None]
    vein = np.exp(-(u - off) ** 2 / 0.006) * 0.16
    col = col * (1 - vein[..., None])
    px[..., 0] = col[..., 0] * mask
    px[..., 1] = col[..., 1] * mask
    px[..., 2] = col[..., 2] * mask
    px[..., 3] = mask
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img

# ----------------------------------------------------------------------------- landscape
POND_C = Vector((13.0, -9.0))
POND_WL = 0.25          # water level (z)
ZEN_C = Vector((-13.0, 11.5))
LEDGE_C = Vector((11.5, -0.4))   # waterfall ledge
TERRAIN_SIZE = 55.0
TERRAIN_RES = 180

PATH_MAIN = [(-25.5, -17.5), (-19.0, -13.0), (-10.5, -13.5), (-4.2, -9.8),
             (-6.5, -13.5), (-3.5, -16.5), (3.5, -17.5), (9.0, -16.5),
             (19.0, -14.8), (20.8, -10.5), (20.0, -6.0), (17.5, -2.5),
             (13.0, -1.2), (9.5, -4.2), (6.0, -7.0), (1.5, -8.5), (-4.2, -9.8)]
PATH_ZEN = [(-19.0, -13.0), (-18.5, -6.5), (-15.5, 0.5), (-13.5, 6.0), (-13.0, 10.0)]

def pond_r(theta):
    r = 5.8 + 1.3 * math.sin(2 * theta + 0.8) + 0.8 * math.sin(3 * theta + 2.1) \
        + 0.4 * math.sin(5 * theta + 1.0)
    return min(9.0, max(4.0, r))

def catmull(points, step=0.35):
    """resample closed/open polyline via catmull-rom; returns dense points."""
    pts = [Vector((p[0], p[1])) for p in points]
    out = []
    closed = pts[0].length_squared - pts[-1].length_squared < 1e-6 or \
        (pts[0] - pts[-1]).length < 0.01
    def P(i):
        if closed:
            return pts[i % len(pts)]
        return pts[max(0, min(len(pts) - 1, i))]
    nseg = 24
    for i in range(len(pts) - (1 if not closed else 0)):
        p0, p1, p2, p3 = P(i - 1), P(i), P(i + 1), P(i + 2)
        a = (p3 - p2).length
        d = p1.length
        dist = ((p2 - p0).length) * 0.5 + 0.25 * a
        steps = max(2, int(dist / step))
        for k in range(steps + 1):
            t = k / steps
            t2, t3 = t * t, t * t * t
            v = 0.5 * ((2 * p1) + (-p0 + p2) * t +
                       (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                       (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append(Vector((v.x, v.y)))
    return out

PATH_DENSE = None
PATH_ZEN_DENSE = None

def path_field():
    global PATH_DENSE, PATH_ZEN_DENSE
    PATH_DENSE = catmull(PATH_MAIN, 0.30)
    PATH_ZEN_DENSE = catmull(PATH_ZEN, 0.30)

def _dist_to_polyline(grid_x, grid_y, poly):
    """numpy: min distance from grid points to polyline points."""
    P = np.array(poly, dtype=np.float64)
    best = np.full(grid_x.shape, 1e9)
    for i in range(0, len(P), 1):
        p = P[i]
        d2 = (grid_x - p[0]) ** 2 + (grid_y - p[1]) ** 2
        np.minimum(best, d2, out=best)
    return np.sqrt(best)

def terrain_z_scalar(x, y, dirt_out=None):
    """scalar terrain height (used for prop placement)."""
    z = 0.0
    z += 1.05 * fbm((x * 0.011, y * 0.011, 0.0), 3, 2.1, 0.55)
    z += 0.32 * fbm((x * 0.05 + 7.3, y * 0.05 - 4.1, 3.3), 2, 2.3, 0.5)
    r = math.hypot(x, y)
    f = sstep(5.5, 11.0, r)
    z = z * f + 0.12 * (1 - f)
    z += (sstep(34.0, 52.0, r) ** 1.4) * 3.4
    z += 0.7 * sstep(40.0, 60.0, r) * fbm((x * 0.02 + 3.1, y * 0.02, 9.9), 2, 2.2, 0.5)
    dx, dy = x - POND_C.x, y - POND_C.y
    d = math.hypot(dx, dy)
    th = math.atan2(dy, dx)
    R = pond_r(th)
    s = sstep(R - 1.9, R + 0.9, d)
    floor = -1.25 - 0.22 * math.sin(3 * th + 1.5)
    z = floor * (1 - s) + z * s
    # waterfall ledge
    ld = math.hypot(x - LEDGE_C.x, y - LEDGE_C.y)
    z += 0.95 * (1 - sstep(0.2, 3.1, ld))
    # zen garden flatten
    zx, zy = (x - ZEN_C.x) / 5.6, (y - ZEN_C.y) / 4.0
    zr = math.hypot(zx, zy)
    zf = 1 - sstep(0.78, 1.0, zr)
    z = z * (1 - zf) + 0.30 * zf
    # path flatten
    if PATH_DENSE is not None:
        pd = min(((x - p.x) ** 2 + (y - p.y) ** 2) ** 0.5 for p in PATH_DENSE)
        pz = min(((x - p.x) ** 2 + (y - p.y) ** 2) ** 0.5 for p in PATH_ZEN_DENSE)
        pd = min(pd, pz)
        pf = 1 - sstep(0.7, 1.6, pd)
        z = z * (1 - pf) + 0.10 * pf
    return z

def build_terrain(col):
    path_field()
    N = TERRAIN_RES
    S = TERRAIN_SIZE
    xs = np.linspace(-S, S, N)
    X, Y = np.meshgrid(xs, xs)
    Z = np.zeros_like(X)
    for i in range(N):
        for j in range(N):
            Z[i, j] = terrain_z_scalar(float(X[i, j]), float(Y[i, j]))
    Z += 0.022 * np.sin(X * 0.9 + 1.7) * np.cos(Y * 0.8 - 0.4) * \
        np.clip(1 - np.abs(fbm_grid(X * 0.05, Y * 0.05)) * 0.4, 0.2, 1)

    # dirt mask
    dirt = np.zeros_like(X)
    pd_main = _dist_to_polyline(X, Y, PATH_DENSE)
    pd_zen = _dist_to_polyline(X, Y, PATH_ZEN_DENSE)
    pd = np.minimum(pd_main, pd_zen)
    dirt = np.clip(1.0 - (pd - 0.55) / 0.7, 0, 1)
    dxg = X - POND_C.x
    dyg = Y - POND_C.y
    dg = np.hypot(dxg, dyg)
    shore = np.clip(1 - np.abs(dg - 6.2) / 1.6, 0, 1) * 0.5
    mottle = np.clip(0.5 + 0.5 * fbm_grid(X * 0.12 + 5, Y * 0.12), 0, 1) * 0.18
    openm = np.clip((pd - 1.4) / 1.0, 0, 1)
    dirt = np.clip(dirt + shore + mottle * openm, 0, 1)

    verts = []
    uv = []
    colors = []
    for i in range(N):
        for j in range(N):
            verts.append((float(X[i, j]), float(Y[i, j]), float(Z[i, j])))
            uv.append((X[i, j] / (2 * S) + 0.5, Y[i, j] / (2 * S) + 0.5))
            colors.append((float(dirt[i, j]), float(dirt[i, j]), float(dirt[i, j])))
    faces = []
    for i in range(N - 1):
        for j in range(N - 1):
            a = i * N + j
            faces.append((a, a + 1, a + N + 1, a + N))
    terrain = make_obj("Terrain", verts, faces, col=col, mat=MAT["M_Terrain"],
                       smooth=True, uv=uv, color_attr="Dirt", color_values=colors)
    return terrain, Z, xs

def fbm_grid(xg, yg, octaves=2):
    out = np.zeros(xg.shape, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        cols = xg.astype(np.float32)
        rows = yg.astype(np.float32)
        # evaluate mathutils.noise in chunks via a simple value-noise fallback
        out_chunk = value_noise(cols * freq + i * 37.0, rows * freq + i * 11.0)
        out += amp * out_chunk
        norm += amp
        amp *= 0.55
        freq *= 2.0
    return out / max(norm, 1e-6)

def value_noise(x, y):
    """fast deterministic value noise in [-1,1] on float arrays."""
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    xf = x - xi
    yf = y - yi
    def h(a, b):
        z = (a * 374761393 + b * 668265263) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 1274126177) & 0xFFFFFFFF
        return (z & 0xFFFFF) / 32768.0 - 1.0
    c00 = h(xi, yi)
    c10 = h(xi + 1, yi)
    c01 = h(xi, yi + 1)
    c11 = h(xi + 1, yi + 1)
    u = xf * xf * (3 - 2 * xf)
    v = yf * yf * (3 - 2 * yf)
    a = c00 + (c10 - c00) * u
    b = c01 + (c11 - c01) * u
    return (a + (b - a) * v) * 2.0

def build_pond_water(col):
    seg = 128
    rings = 20
    verts = [(0.0, 0.0, POND_WL)]
    uv = [(0.5, 0.5)]
    faces = []
    prev = []
    for i in range(1, rings + 1):
        fr = i / rings
        row = []
        for j in range(seg):
            th = 2 * math.pi * j / seg
            R = pond_r(th) * 0.985
            wobble = 1 + 0.02 * math.sin(th * 7 + 1.2) * math.sin(th * 3 + 0.4)
            rr = R * fr * wobble
            x = POND_C.x + rr * math.cos(th)
            y = POND_C.y + rr * math.sin(th)
            z = POND_WL + 0.006 * math.sin(th * 5 + fr * 9) * math.sin(th * 2 + fr * 4)
            verts.append((x, y, z))
            uv.append((x / 110 + 0.5, y / 110 + 0.5))
            row.append(len(verts) - 1)
        if i == 1:
            for j in range(seg):
                faces.append((0, row[j], row[(j + 1) % seg]))
        else:
            for j in range(seg):
                faces.append((prev[j], row[j], row[(j + 1) % seg], prev[(j + 1) % seg]))
        prev = row
    return make_obj("PondWater", verts, faces, col=col, mat=MAT["M_Water"],
                    smooth=True, uv=uv)

def build_gravel(col):
    # raked gravel courtyard (zen garden)
    rx, ry = 5.3, 3.8
    nx, ny = 64, 44
    rocks = [(-15.6, 9.6, 0.55), (-10.6, 13.1, 0.45), (-13.4, 8.9, 0.4)]
    verts, uv, faces = [], [], []
    grid = np.zeros((ny, nx, 3))
    for i in range(ny):
        for j in range(nx):
            u = i / (ny - 1) * 2 - 1
            v = j / (nx - 1) * 2 - 1
            x = ZEN_C.x + u * rx
            y = ZEN_C.y + v * ry
            d = math.hypot(u, v)
            if d > 1.0:
                x = ZEN_C.x + u / d * rx
                y = ZEN_C.y + v / d * ry
            z = 0.30
            # raked rings around rocks
            ring = 0.0
            for (rxp, ryp, rr) in rocks:
                dd = math.hypot(x - rxp, y - ryp)
                ring = max(ring, math.sin(dd * 26.0) * sstep(rr + 1.4, rr + 0.5, dd) *
                           (1 - sstep(rr - 0.4, rr + 0.2, dd)))
            lines = math.sin(y * 24.0 + 0.6) * (1 - sstep(0.6, 2.0,
                       min(math.hypot(x - rxp, y - ryp) for (rxp, ryp, rr) in rocks)))
            z += 0.030 * max(ring, lines * 0.8)
            verts.append((x, y, z))
            uv.append((x / 12 + 0.5, y / 12 + 0.5))
            grid[i, j] = (len(verts) - 1, x, y)
    for i in range(ny - 1):
        for j in range(nx - 1):
            d0 = math.hypot(*(grid[i, j][1:2] * 0 + 1)) if False else 1.0
            u0 = (grid[i, j][1] - ZEN_C.x) / rx
            v0 = (grid[i, j][2] - ZEN_C.y) / ry
            u1 = (grid[i, j + 1][1] - ZEN_C.x) / rx
            v1 = (grid[i, j + 1][2] - ZEN_C.y) / ry
            u2 = (grid[i + 1, j][1] - ZEN_C.x) / rx
            v2 = (grid[i + 1, j][2] - ZEN_C.y) / ry
            u3 = (grid[i + 1, j + 1][1] - ZEN_C.x) / rx
            v3 = (grid[i + 1, j + 1][2] - ZEN_C.y) / ry
            if (u0 * u0 + v0 * v0) > 1.06 and (u3 * u3 + v3 * v3) > 1.06:
                continue
            faces.append((int(grid[i, j][0]), int(grid[i, j + 1][0]),
                          int(grid[i + 1, j + 1][0]), int(grid[i + 1, j][0])))
    return make_obj("GravelZen", verts, faces, col=col, mat=MAT["M_Gravel"],
                    smooth=True, uv=uv), rocks

def build_path_stones(col):
    rng = random.Random(SEED + 5)
    objs = []
    skip_seg = None
    p0 = Vector((9.0, -16.5)); p1 = Vector((19.0, -14.8))
    i = 0
    pts = list(PATH_DENSE) + [Vector(p) for p in PATH_ZEN_DENSE]
    acc = 0.0
    last = None
    for p in pts:
        if last is None:
            last = p
            continue
        d = (p - last).length
        acc += d
        if acc < 0.72:
            continue
        acc = 0.0
        # skip stones on bridge span
        ab = p1 - p0
        t = max(0, min(1, (p - p0).dot(ab) / ab.length_squared))
        q = p0 + ab * t
        if (p - q).length < 0.9:
            last = p
            continue
        z = terrain_z_scalar(p.x, p.y)
        jx = rng.uniform(-0.22, 0.22)
        jy = rng.uniform(-0.22, 0.22)
        sx = rng.uniform(0.28, 0.44)
        sy = rng.uniform(0.22, 0.34)
        h = 0.085
        v, f = ico_displaced(1.0, 2, scale=(sx, sy, 0.16), detail=0.22,
                             seed_off=i * 1.7)
        m = Matrix.Translation((p.x + jx, p.y + jy, z + 0.015)) @ \
            Matrix.Rotation(rng.uniform(0, math.pi), 3, 'Z').to_4x4()
        objs.append(make_obj(f"StoneTmp{i}", v, f, mat=MAT["M_Stone"]))
        objs[-1].matrix_world = m
        last = p
    st = join(objs, "PathStones")
    if st:
        for o in objs:
            if o != st:
                pass
    return st

# ----------------------------------------------------------------------------- pagoda
PLAT_TOP = 0.90
STORIES = [
    # (half floor, wall height, eave half, roof rise, corner lift)
    (3.80, 2.55, 5.10, 1.50, 0.55),
    (3.45, 2.30, 4.60, 1.38, 0.50),
    (3.10, 2.05, 4.12, 1.26, 0.44),
    (2.78, 1.85, 3.66, 1.14, 0.40),
    (2.48, 1.65, 3.22, 1.02, 0.35),
]
SQ = 2.6  # squircle exponent

def story_zlevels():
    levels = []
    zstart = PLAT_TOP
    for (w, wh, A, H, lift) in STORIES:
        ztop = zstart + wh
        zeave = ztop + 0.18
        zridge = zeave + H
        levels.append(dict(w=w, wh=wh, A=A, H=H, lift=lift, B=0.16 * A,
                           zstart=zstart, ztop=ztop, zeave=zeave, zridge=zridge))
        zstart = zeave - 0.35
    return levels

def roof_z(x, y, L):
    A, B, H, lift = L["A"], L["B"], L["H"], L["lift"]
    ax, ay = abs(x) / A, abs(y) / A
    d = (ax ** SQ + ay ** SQ) ** (1.0 / SQ)
    s0 = B / A
    u = 0.0 if d <= s0 else min(1.0, (d - s0) / (1.0 - s0))
    z = H * (1.0 - u ** 1.55)
    z += lift * (u ** 1.35) * (ax * ay) ** 3
    return z + L["zeave"]

def roof_grad(x, y, L, e=0.06):
    gx = (roof_z(x + e, y, L) - roof_z(x - e, y, L)) / (2 * e)
    gy = (roof_z(x, y + e, L) - roof_z(x, y - e, L)) / (2 * e)
    return gx, gy

def _profile(w, r, lip, arc_drop):
    ns = 8
    prof = [(-w / 2 - lip, -lip - 0.024)]
    for k in range(ns + 1):
        x = -w / 2 + w * k / ns
        prof.append((x, math.sqrt(max(r * r - x * x, 0.0)) - arc_drop))
    prof.append((w / 2 + lip, -lip - 0.024))
    return prof

def _rings_to_mesh(prof, z_list, scales, scallop, front_idx=0):
    """build a closed solid from profile rings at heights z_list; returns (verts, faces)."""
    bm = bmesh.new()
    n = len(prof)
    ring_verts = []
    for (z, sc) in zip(z_list, scales):
        front = (z_list.index(z) == front_idx) if z in z_list[:1] else False
        pts = []
        for i in range(n):
            px, py = prof[i]
            px *= sc
            py = py * sc - 0.006
            if front:
                py += scallop * math.sin(math.pi * (px / w_of(prof) + 0.5))
            pts.append(bm.verts.new((px, py, z)))
        ring_verts.append(pts)
    for pts in ring_verts:
        bm.faces.new(pts)
    for a, b in zip(ring_verts[:-1], ring_verts[1:]):
        edges = []
        for i in range(n):
            e = bm.edges.get((a[i], b[i])) or bm.edges.new((a[i], b[i]))
            edges.append(e)
        bmesh.ops.bridge_loops(bm, edges=edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    verts = [tuple(v.co) for v in bm.verts]
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return verts, faces

def w_of(prof):
    return max(p[0] for p in prof) - min(p[0] for p in prof)

def _tile_unit(w=0.21, l=0.26, r=0.105, scallop=0.014):
    """kawara tile: local X width, Y up, Z uphill. Scallop at lower (front) edge."""
    prof = _profile(w, r, 0.013, 0.024)
    return _rings_to_mesh(prof, [-l / 2, 0.0, l / 2], [1.0, 1.0, 0.94], scallop, front_idx=0)

def _cap_unit(w=0.24, l=0.30, r=0.082, scallop=0.006):
    prof = _profile(w, r, 0.010, 0.016)
    return _rings_to_mesh(prof, [-l / 2, l / 2], [1.0, 0.92], scallop, front_idx=0)

def build_roof_tiles(col, levels):
    tb = MeshBuilder()   # tiles (incl. caps)
    sb = MeshBuilder()   # substrate
    gb = MeshBuilder()   # gold corner discs
    TILE = _tile_unit()
    CAP = _cap_unit()
    DISC = None
    for L in levels:
        A, B = L["A"], L["B"]
        z_eave = L["zeave"]
        # ---- substrate grid (masked grid with faces)
        n = 56
        sb2 = MeshBuilder()
        grid = np.full((n + 1, n + 1), -1, dtype=int)
        for i in range(n + 1):
            for j in range(n + 1):
                x = -A + 0.06 + (2 * A - 0.12) * i / n
                y = -A + 0.06 + (2 * A - 0.12) * j / n
                ax, ay = abs(x) / A, abs(y) / A
                d = (ax ** SQ + ay ** SQ) ** (1 / SQ)
                if d > 0.94:
                    continue
                grid[i, j] = len(sb2.verts)
                sb2.add([(x, y, roof_z(x, y, L) - 0.062)], [])
        for i in range(n):
            for j in range(n):
                i00, i10 = grid[i, j], grid[i + 1, j]
                i01, i11 = grid[i, j + 1], grid[i + 1, j + 1]
                if i00 >= 0 and i10 >= 0 and i01 >= 0 and i11 >= 0:
                    sb2.add([], [(i00, i10, i11, i01)])
        sb.merge(sb2)
        # ---- tiles on world grid
        step = 0.225
        nxi = int((2 * A) / step)
        for i in range(nxi + 1):
            x = -A + 0.12 + step * i
            if abs(x) > A - 0.10:
                continue
            for j in range(nxi + 1):
                y = -A + 0.12 + step * j
                if abs(y) > A - 0.10:
                    continue
                ax, ay = abs(x) / A, abs(y) / A
                d = (ax ** SQ + ay ** SQ) ** (1 / SQ)
                s0 = B / A
                if d < s0 + 0.055 or d > 0.955:
                    continue
                if abs(ax - ay) < 0.11:
                    continue  # hip handled separately
                gx, gy = roof_grad(x, y, L)
                z = roof_z(x, y, L)
                nrm = Vector((-gx, -gy, 1.0)).normalized()
                uph = Vector((-gx, -gy, 0.0)).normalized()
                tang = nrm.cross(uph).normalized()
                m = Matrix(((tang.x, uph.x, nrm.x, 0.0),
                           (tang.y, uph.y, nrm.y, 0.0),
                           (tang.z, uph.z, nrm.z, 0.0)))
                m = m.to_4x4()
                m[0][3], m[1][3], m[2][3] = x, y, z - 0.018
                tb.add_m(TILE[0], TILE[1], m)
        # ---- hip caps
        for sx in (1, -1):
            for sy in (1, -1):
                c_e = Vector((sx * (A - 0.10), sy * (A - 0.10), roof_z(sx * (A - 0.10), sy * (A - 0.10), L)))
                c_r = Vector((sx * B * 0.789, sy * B * 0.789, roof_z(sx * B * 0.789, sy * B * 0.789, L)))
                segs = 22
                for k in range(segs + 1):
                    t = k / segs
                    p = c_e.lerp(c_r, t)
                    gx, gy = roof_grad(p.x, p.y, L)
                    z = roof_z(p.x, p.y, L) + 0.02
                    nrm = Vector((-gx, -gy, 1.0)).normalized()
                    uph = Vector(((c_r - c_e).x, (c_r - c_e).y, 0.0))
                    uph = uph.normalized() if uph.length > 1e-5 else Vector((-gx, -gy, 0)).normalized()
                    nrm = (nrm + uph * 0.35).normalized()
                    tang = nrm.cross(uph).normalized()
                    m = Matrix(((tang.x, uph.x, nrm.x, 0.0),
                                (tang.y, uph.y, nrm.y, 0.0),
                                (tang.z, uph.z, nrm.z, 0.0))).to_4x4()
                    m[0][3], m[1][3], m[2][3] = p.x, p.y, z
                    tb.add_m(CAP[0], CAP[1], m)
        # ---- eave edge caps + corner discs
        for side in range(4):
            for sgn in (1, -1):
                # side 0: y=+sgn*A line, x along; side 1: x=+sgn*A line
                cnt = int((2 * A - 0.5) / 0.24)
                for k in range(cnt + 1):
                    t = -A + 0.25 + (2 * A - 0.5) * k / cnt
                    if side == 0:
                        x, y = t, sgn * (A - 0.085)
                    else:
                        x, y = sgn * (A - 0.085), t
                    if abs(x) > A - 0.18 and abs(y) > A - 0.18:
                        continue
                    gx, gy = roof_grad(x, y, L)
                    z = roof_z(x, y, L) + 0.012
                    nrm = Vector((-gx, -gy, 1.0)).normalized()
                    if side == 0:
                        uph = Vector((0, -sgn, 0))
                    else:
                        uph = Vector((-sgn, 0, 0))
                    uph = uph + nrm * (-uph.dot(nrm))
                    uph.normalize()
                    nrm = (nrm + uph * 0.5).normalized()
                    tang = nrm.cross(uph).normalized()
                    m = Matrix(((tang.x, uph.x, nrm.x, 0.0),
                                (tang.y, uph.y, nrm.y, 0.0),
                                (tang.z, uph.z, nrm.z, 0.0))).to_4x4()
                    m[0][3], m[1][3], m[2][3] = x, y, z
                    tb.add_m(CAP[0], CAP[1], m)
        # corner gold discs (hishegaeshi accent)
        for sx in (1, -1):
            for sy in (1, -1):
                k = 0.985 * (2.0 ** (-1.0 / SQ))
                x, y = sx * k * A, sy * k * A
                z = roof_z(x, y, L) + 0.03
                nrm = Vector((sx, sy, 0.55)).normalized()
                dv, df = cyl_profile(0.105, 0.105, 0.035, 10)
                rot = nrm.to_track_quat('Z', 'Y').to_matrix().to_4x4()
                mv2 = Matrix.Translation((x, y, z)) @ rot
                gb.add_m(dv, df, mv2)
    tiles = make_obj("PagodaRoofTiles", tb.verts, tb.faces, col=col,
                     mat=MAT["M_RoofTile"], smooth=True)
    sub = make_obj("PagodaRoofSub", sb.verts, sb.faces, col=col,
                   mat=MAT["M_PaperDark"], smooth=True)
    gold = make_obj("PagodaGold", gb.verts, gb.faces, col=col, mat=MAT["M_Gold"],
                    smooth=True)
    return tiles, sub, gold

def build_pagoda(col):
    levels = story_zlevels()
    rng = random.Random(SEED + 11)
    stone_parts = []
    vermil_parts = []
    lattice_parts = []
    bracket_parts = []
    rail_parts = []
    wall_parts = []
    dark_parts = []
    # ---- platform & stairs
    for (hx, h, z0) in [(6.1, 0.24, -0.24), (5.85, 0.28, 0.0), (5.55, 0.62, 0.28)]:
        v, f = box_verts(hx, hx, h, z0=z0)
        stone_parts.append(make_obj("pl", v, f, mat=MAT["M_Stone"]))
    # stairs
    for i in range(6):
        top_z = PLAT_TOP - i * 0.13
        y0 = -(5.55 + 0.34 * i)
        v, f = box_verts(0.85, 0.17, top_z, z0=0.0, cy=y0 - 0.17)
        stone_parts.append(make_obj("st", v, f, mat=MAT["M_Stone"]))
    # stair cheeks
    for sgn in (1, -1):
        x0 = sgn * 0.93
        pts = [
            (x0, -5.60, 0.0), (x0 + sgn * 0.14, -5.60, 0.0),
            (x0 + sgn * 0.14, -7.70, 0.0), (x0, -7.70, 0.0),
            (x0, -5.60, 0.94), (x0 + sgn * 0.14, -5.60, 0.94),
            (x0 + sgn * 0.14, -7.70, 0.22), (x0, -7.70, 0.22),
        ]
        f = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2),
             (2, 6, 7, 3), (3, 7, 4, 0)]
        stone_parts.append(make_obj("ck", pts, f, mat=MAT["M_Stone"]))
    plat = join(stone_parts, "PagodaPlatform")
    if plat:
        md = plat.modifiers.new("Bevel", 'BEVEL')
        md.width = 0.02
        md.segments = 2
    # ---- per story
    for si, L in enumerate(levels):
        w, A = L["w"], L["A"]
        c = w - 0.10
        z0, z1, ze = L["zstart"], L["ztop"], L["zeave"]
        wh = L["wh"]
        # floor band ring (eave soffit band)
        band_out = A - 0.10
        band_in = w - 0.06
        band_h = 0.17
        for side in range(4):
            if side == 0:
                v, f = box_verts(band_out, (band_out - band_in) / 2, band_h,
                                 z0=ze - 0.15, cy=(band_out + band_in) / 2)
            elif side == 1:
                v, f = box_verts(band_out, (band_out - band_in) / 2, band_h,
                                 z0=ze - 0.15, cy=-(band_out + band_in) / 2)
            elif side == 2:
                v, f = box_verts((band_out - band_in) / 2, band_out, band_h,
                                 z0=ze - 0.15, cx=(band_out + band_in) / 2)
            else:
                v, f = box_verts((band_out - band_in) / 2, band_out, band_h,
                                 z0=ze - 0.15, cx=-(band_out + band_in) / 2)
            wall_parts.append(make_obj(f"band{si}{side}", v, f, mat=MAT["M_Wood"]))
        # walls (south face has opening on every story)
        for side in range(4):
            if side == 0:  # south
                seg_w = c - 0.98
                for sgn in (1, -1):
                    v, f = box_verts(seg_w / 2, 0.065, wh, z0=z0,
                                     cx=sgn * (0.98 + seg_w / 2), cy=-c)
                    wall_parts.append(make_obj(f"wall{si}s{side}{sgn}", v, f,
                                               mat=MAT["M_WoodLight"]))
                # lintel above opening
                v, f = box_verts(0.98, 0.065, 0.30, z0=z1 - 0.30, cy=-c)
                wall_parts.append(make_obj(f"wall{si}lintel", v, f, mat=MAT["M_WoodLight"]))
            elif side == 1:  # north
                v, f = box_verts(c, 0.065, wh, z0=z0, cy=c)
                wall_parts.append(make_obj(f"wall{si}s{side}", v, f, mat=MAT["M_WoodLight"]))
            elif side == 2:  # east
                v, f = box_verts(0.065, c, wh, z0=z0, cx=c)
                wall_parts.append(make_obj(f"wall{si}s{side}", v, f, mat=MAT["M_WoodLight"]))
            else:  # west
                v, f = box_verts(0.065, c, wh, z0=z0, cx=-c)
                wall_parts.append(make_obj(f"wall{si}s{side}", v, f, mat=MAT["M_WoodLight"]))
        # interior dark box
        v, f = box_verts(w - 0.40, w - 0.40, wh - 0.10, z0=z0 + 0.05)
        dark_parts.append(make_obj(f"dark{si}", v, f, mat=MAT["M_PaperDark"]))
        # columns: 4 corners + 3 per side
        colpos = []
        for sxc in (1, -1):
            for syc in (1, -1):
                colpos.append((sxc * c, syc * c))
        for sgn in (1, -1):
            for t in (-0.5, 0.0, 0.5):
                colpos.append((c * sgn, c * t))
                colpos.append((c * t, c * sgn))
        for (px, py) in colpos:
            v, f = cyl_profile(0.088, 0.072, wh + 0.06, 12, cap=True)
            o = make_obj(f"col{si}", v, f, mat=MAT["M_Vermilion"], smooth=True)
            o.location = (px, py, z0 - 0.02)
            vermil_parts.append(o)
        # ring beams under band
        for side in range(4):
            sgn = 1 if side in (0, 1) else -1
            off = sgn * (c + 0.02)
            if side == 0:
                v, f = box_verts(c + 0.12, 0.08, 0.20, z0=ze - 0.35, cy=-(c + 0.02))
            elif side == 1:
                v, f = box_verts(c + 0.12, 0.08, 0.20, z0=ze - 0.35, cy=c + 0.02)
            elif side == 2:
                v, f = box_verts(0.08, c + 0.12, 0.20, z0=ze - 0.35, cx=c + 0.02)
            else:
                v, f = box_verts(0.08, c + 0.12, 0.20, z0=ze - 0.35, cx=-(c + 0.02))
            vermil_parts.append(make_obj(f"beam{si}{side}", v, f, mat=MAT["M_Vermilion"]))
        # brackets (tokyo) under beams
        for side in range(4):
            cnt = int(2 * c / 0.44)
            for k in range(cnt + 1):
                t = -c + (2 * c) * k / cnt
                if side == 0:
                    bx, by = t, -(c + 0.10)
                    out = Vector((0, -1, 0))
                elif side == 1:
                    bx, by = t, c + 0.10
                    out = Vector((0, 1, 0))
                elif side == 2:
                    bx, by = c + 0.10, t
                    out = Vector((1, 0, 0))
                else:
                    bx, by = -(c + 0.10), t
                    out = Vector((-1, 0, 0))
                bzb = ze - 0.35
                # post
                v, f = box_verts(0.026, 0.026, 0.15, z0=bzb - 0.16, cx=bx, cy=by)
                bracket_parts.append(make_obj(f"br{si}{side}{k}", v, f, mat=MAT["M_Wood"]))
                # arm (extends outward from post)
                v, f = box_verts(0.11, 0.026, 0.05, z0=bzb - 0.02)
                arm = make_obj(f"bra{si}{side}{k}", v, f, mat=MAT["M_Wood"])
                arm.location = (bx + out.x * 0.11, by + out.y * 0.11, 0)
                if out.x != 0:
                    arm.rotation_euler = (0, 0, math.pi / 2)
                bracket_parts.append(arm)
        # lattice bays
        for side in range(4):
            sgn = 1 if side in (1, 2) else -1
            bay_w = c / 2 - 0.16
            bay_h = wh - 0.62
            zb = z0 + 0.32
            nvert = max(3, int(bay_w / 0.085))
            for k in range(4):
                t = -1.5 * c + (c / 2) * (k + 0.5)
                if side in (0, 1):
                    cx, cy = t, sgn * c
                else:
                    cx, cy = sgn * c, t
                if side == 0 and abs(t) < 1.05:
                    # opening bay: shoji doors on ground floor
                    if si == 0:
                        for sgn2 in (1, -1):
                            dw = 0.80
                            lb = MeshBuilder()
                            lb.add(*box_verts(dw / 2, 0.02, bay_h, z0=0.0),
                                     Matrix.Translation((sgn2 * 0.45, 0, 0)))
                            nv2 = max(3, int(dw / 0.09))
                            for q in range(nv2 + 1):
                                vx = -dw / 2 + dw * q / nv2
                                lb.add(*box_verts(0.014, 0.018, bay_h, z0=0.0, cx=vx))
                            for q in range(2):
                                hz = bay_h * (0.33 + 0.34 * q)
                                lb.add(*box_verts(dw / 2, 0.018, 0.026, z0=hz, cx=0))
                            o = make_obj(f"shoji{si}{sgn2}", lb.verts, lb.faces,
                                         mat=MAT["M_WoodLight"])
                            o.location = (cx + sgn2 * 0.35, cy - 0.055, zb)
                            lattice_parts.append(o)
                    continue
                lb = MeshBuilder()
                lb.add(*box_verts(bay_w / 2, 0.022, 0.05, z0=0.0))
                lb.add(*box_verts(bay_w / 2, 0.022, 0.05, z0=bay_h - 0.05))
                lb.add(*box_verts(0.05, 0.022, bay_h, z0=0.0, cx=-bay_w / 2))
                lb.add(*box_verts(0.05, 0.022, bay_h, z0=0.0, cx=bay_w / 2))
                for q in range(nvert + 1):
                    vx = -bay_w / 2 + bay_w * q / nvert
                    lb.add(*box_verts(0.016, 0.018, bay_h - 0.10, z0=0.05, cx=vx))
                for q in range(2):
                    hz = bay_h * (0.34 + 0.33 * q)
                    lb.add(*box_verts(bay_w / 2 - 0.05, 0.018, 0.030, z0=hz))
                o = make_obj(f"latt{si}{side}{k}", lb.verts, lb.faces,
                             mat=MAT["M_WoodLight"])
                ox = cx + (0.045 * sgn if side in (2, 3) else 0.0)
                oy = cy + (0.045 * sgn if side in (0, 1) else 0.0)
                o.location = (ox, oy, zb)
                if side in (2, 3):
                    o.rotation_euler = (0, 0, math.pi / 2)
                lattice_parts.append(o)
        # railings
        Ar = A - 0.42
        zr0 = ze - 0.02
        for side in range(4):
            sgn = 1 if side in (1, 2) else -1
            cnt = int(2 * Ar / 0.46)
            for k in range(cnt + 1):
                t = -Ar + (2 * Ar) * k / cnt
                if side == 0 and abs(t) < 0.80 and si == 0:
                    continue
                if side == 0:
                    px, py = t, -Ar
                elif side == 1:
                    px, py = t, Ar
                elif side == 2:
                    px, py = Ar, t
                else:
                    px, py = -Ar, t
                v, f = box_verts(0.024, 0.024, 0.46, z0=zr0, cx=px, cy=py)
                rail_parts.append(make_obj(f"rp{si}{side}{k}", v, f,
                                           mat=MAT["M_Vermilion"]))
            # rails
            for hz in (0.44, 0.225):
                hh = 0.055 if hz > 0.3 else 0.045
                if side == 0:
                    if si == 0:
                        for sgn2 in (1, -1):
                            v, f = box_verts((Ar - 0.80) / 2, 0.03, hh,
                                             z0=zr0 + hz, cx=sgn2 * (0.80 + (Ar - 0.80) / 2), cy=-Ar)
                            rail_parts.append(make_obj(f"rr{si}{side}{hz}{sgn2}", v, f,
                                                       mat=MAT["M_Vermilion"]))
                    else:
                        v, f = box_verts(Ar, 0.03, hh, z0=zr0 + hz, cy=-Ar)
                        rail_parts.append(make_obj(f"rr{si}{side}{hz}", v, f,
                                                   mat=MAT["M_Vermilion"]))
                elif side == 1:
                    v, f = box_verts(Ar, 0.03, hh, z0=zr0 + hz, cy=Ar)
                    rail_parts.append(make_obj(f"rr{si}{side}{hz}", v, f,
                                               mat=MAT["M_Vermilion"]))
                elif side == 2:
                    v, f = box_verts(0.03, Ar, hh, z0=zr0 + hz, cx=Ar)
                    rail_parts.append(make_obj(f"rr{si}{side}{hz}", v, f,
                                               mat=MAT["M_Vermilion"]))
                else:
                    v, f = box_verts(0.03, Ar, hh, z0=zr0 + hz, cx=-Ar)
                    rail_parts.append(make_obj(f"rr{si}{side}{hz}", v, f,
                                               mat=MAT["M_Vermilion"]))
    # ---- finial (sorin)
    ztop = levels[-1]["zridge"]
    fb = []
    v, f = box_verts(0.55, 0.55, 0.10, z0=ztop - 0.04)
    fb.append(make_obj("fp", v, f, mat=MAT["M_Gold"]))
    zc = ztop + 0.06
    for (r0, r1, h) in [(0.30, 0.30, 0.07), (0.24, 0.15, 0.16), (0.19, 0.055, 0.26)]:
        v, f = cyl_profile(r0, r1, h, 14, cap=True)
        o = make_obj("fc", v, f, mat=MAT["M_Gold"], smooth=True)
        o.location.z = zc
        zc += h
        fb.append(o)
    for k in range(4):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16,
                              radius1=0.185, radius2=0.185, depth=0.05)
        me = bpy.data.meshes.new("ring")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        o = bpy.data.objects.new(f"fr{k}", me)
        col.objects.link(o)
        o.location = (0, 0, zc + 0.05 + k * 0.115)
        o.data.materials.append(MAT["M_Gold"])
        fb.append(o)
    zc += 4 * 0.115 + 0.03
    v, f = box_verts(0.065, 0.013, 0.32, z0=zc)
    fb.append(make_obj("fspade", v, f, mat=MAT["M_Gold"]))
    zc += 0.34
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.085)
    me = bpy.data.meshes.new("ftip")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new("ftip", me)
    col.objects.link(o)
    o.location = (0, 0, zc + 0.06)
    o.data.materials.append(MAT["M_Gold"])
    fb.append(o)
    # ---- merge groups
    def jn(names_list, name):
        ob = join(names_list, name)
        return ob
    walls = jn(wall_parts, "PagodaWalls")
    dark = jn(dark_parts, "PagodaInterior")
    cols = jn(vermil_parts, "PagodaColumns")
    latt = jn(lattice_parts, "PagodaLattice")
    brk = jn(bracket_parts, "PagodaBrackets")
    rail = jn(rail_parts, "PagodaRailings")
    fin = jn(fb, "PagodaFinial")
    tiles, sub, gold = build_roof_tiles(col, levels)
    # join finial into gold, keep stone cap separate? finial contains stone base:
    return dict(platform=plat, walls=walls, interior=dark, columns=cols,
                lattice=latt, brackets=brk, railings=rail, finial=fin,
                tiles=tiles, sub=sub, gold=gold, levels=levels)

# ----------------------------------------------------------------------------- trees
def _ring_branch(start, direction, length, radius, segs=5, ring_seg=8,
                 curve=0.30, up_bias=0.30, rng=None, node_bulge=0.0):
    """tapered curved branch built from rings. returns (verts, faces, end, end_dir)."""
    rng = rng or random.Random(1)
    start = Vector(start); d = Vector(direction).normalized()
    step = length / segs
    rings = []
    pos = start
    for i in range(segs + 1):
        t = i / segs
        r = radius * max(0.12, (1.0 - 0.78 * t) ** 0.9)
        pts = []
        # basis
        up = Vector((0, 0, 1))
        side = d.cross(up)
        if side.length < 1e-4:
            side = Vector((1, 0, 0))
        side.normalize()
        n = d.cross(side).normalized()
        for s in range(ring_seg):
            a = 2 * math.pi * s / ring_seg
            pts.append(Vector(pos) + (side * math.cos(a) + n * math.sin(a)) * r)
        rings.append(pts)
        if i < segs:
            turn = rng.uniform(0, 2 * math.pi)
            mag = curve * (0.55 + rng.random() * 0.9) * (0.6 + 0.5 * t)
            d = (d + Vector((math.cos(turn) * mag, math.sin(turn) * mag,
                             up_bias + rng.uniform(0, 0.35)))).normalized()
            pos = pos + d * step
    verts = []
    faces = []
    for ri, pts in enumerate(rings):
        base = len(verts)
        for p in pts:
            verts.append(tuple(p))
        if ri == 0:
            verts.append(tuple(start))
            for s in range(ring_seg):
                faces.append((base + 1 + s, base + 1 + (s + 1) % ring_seg, base + ring_seg))
        for s in range(ring_seg):
            a0, a1 = base + s, base + 1 + s
            b0, b1 = a0 + ring_seg, a1 + ring_seg
            if ri < len(rings) - 1:
                faces.append((a0, b0, b1, a1))
    end = Vector(pos)
    return verts, faces, end, d

def _blob(r, detail=0.24, scale=(1.25, 1.1, 0.85), seed_off=0.0, subdiv=2):
    return ico_displaced(r, subdiv, scale=scale, detail=detail, seed_off=seed_off)

def build_sakura(x, y, h, seed):
    rng = random.Random(seed)
    base_z = terrain_z_scalar(x, y) - 0.06
    trunk_v, trunk_f, end, ed = _ring_branch(
        (0, 0, base_z), (rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), 1.0),
        h * 0.52, 0.115 * h / 4.8, segs=6, curve=0.42, up_bias=0.42, rng=rng)
    all_v, all_f = list(trunk_v), list(trunk_f)
    def add(verts, faces, mat_offset=0):
        base = len(all_v)
        all_v.extend(verts)
        for f in faces:
            all_f.append(tuple(i + base for i in f))
    blobs = []
    def spawn(pos, d, length, radius, depth):
        nonlocal blobs
        v, f, e2, d2 = _ring_branch(pos, d, length, radius,
                                     segs=max(3, 5 - depth), curve=0.5 + depth * 0.12,
                                     up_bias=0.5 - depth * 0.12, rng=rng)
        add(v, f)
        if depth <= 1:
            for _ in range(3 if depth == 1 else 4):
                br = rng.uniform(0.55, 0.95) * (h / 4.8)
                off = Vector((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
                              rng.uniform(-0.15, 0.45))) * br
                blobs.append((e2 + off, br))
        if depth < 2:
            n_child = 2
            for _ in range(n_child):
                az = rng.uniform(0, 2 * math.pi)
                el = rng.uniform(0.5, 1.2)
                nd = Vector((math.sin(el) * math.cos(az), math.sin(el) * math.sin(az),
                             math.cos(el)))
                spawn(e2 + d2 * 0.05, nd, length * 0.62, radius * 0.55, depth + 1)
    for _ in range(5):
        az = rng.uniform(0, 2 * math.pi)
        el = rng.uniform(0.45, 0.95)
        nd = Vector((math.sin(el) * math.cos(az), math.sin(el) * math.sin(az),
                     math.cos(el) * 0.9))
        spawn(end, nd, h * 0.40, 0.062 * h / 4.8, 0)
    return all_v, all_f, blobs, base_z

def build_maple(x, y, h, seed):
    rng = random.Random(seed)
    base_z = terrain_z_scalar(x, y) - 0.05
    trunk_v, trunk_f, end, ed = _ring_branch(
        (0, 0, base_z), (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 1.0),
        h * 0.6, 0.09 * h / 3.6, segs=5, curve=0.55, up_bias=0.5, rng=rng)
    all_v, all_f = list(trunk_v), list(trunk_f)
    fronds = []
    def spawn(pos, d, length, radius, depth):
        v, f, e2, d2 = _ring_branch(pos, d, length, radius,
                                     segs=max(3, 4 - depth), curve=0.6,
                                     up_bias=0.45, rng=rng)
        base = len(all_v)
        all_v.extend(v)
        for ff in f:
            all_f.append(tuple(i + base for i in ff))
        if depth <= 1:
            for _ in range(5 if depth == 1 else 7):
                off = Vector((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6),
                              rng.uniform(-0.25, 0.5))) * (0.55 * h / 3.6)
                fronds.append((e2 + off, rng.uniform(0.55, 0.9) * h / 3.6))
        if depth < 2:
            for _ in range(2):
                az = rng.uniform(0, 2 * math.pi)
                el = rng.uniform(0.4, 1.0)
                nd = Vector((math.sin(el) * math.cos(az), math.sin(el) * math.sin(az),
                             math.cos(el)))
                spawn(e2, nd, length * 0.55, radius * 0.5, depth + 1)
    for _ in range(5):
        az = rng.uniform(0, 2 * math.pi)
        el = rng.uniform(0.5, 1.05)
        nd = Vector((math.sin(el) * math.cos(az), math.sin(el) * math.sin(az),
                     math.cos(el) * 0.8))
        spawn(end, nd, h * 0.38, 0.05 * h / 3.6, 0)
    return all_v, all_f, fronds, base_z

def build_pine(x, y, h, seed):
    rng = random.Random(seed)
    base_z = terrain_z_scalar(x, y) - 0.06
    # dramatic S-curve trunk
    lean = rng.uniform(0.35, 0.6)
    az = rng.uniform(0, 2 * math.pi)
    lean_v = Vector((math.cos(az) * lean, math.sin(az) * lean, 1.0)).normalized()
    trunk_v, trunk_f, end, ed = _ring_branch(
        (0, 0, base_z), lean_v, h * 0.55, 0.13 * h / 5.5, segs=7,
        curve=0.75, up_bias=0.22, rng=rng, ring_seg=10)
    all_v, all_f = list(trunk_v), list(trunk_f)
    clouds = []
    def spawn(pos, d, length, radius, depth):
        v, f, e2, d2 = _ring_branch(pos, d, length, radius,
                                     segs=4, curve=0.35, up_bias=0.06, rng=rng)
        base = len(all_v)
        all_v.extend(v)
        for ff in f:
            all_f.append(tuple(i + base for i in ff))
        if depth == 0:
            clouds.append((e2 + d2 * 0.25, rng.uniform(0.9, 1.5) * h / 5.5))
        if depth < 1:
            for _ in range(2):
                az2 = rng.uniform(0, 2 * math.pi)
                el = rng.uniform(0.75, 1.25)
                nd = Vector((math.sin(el) * math.cos(az2), math.sin(el) * math.sin(az2),
                             math.cos(el) * 0.6))
                spawn(e2, nd, length * 0.5, radius * 0.5, 1)
    for _ in range(6):
        az = rng.uniform(0, 2 * math.pi)
        el = rng.uniform(0.9, 1.45)
        nd = Vector((math.sin(el) * math.cos(az), math.sin(el) * math.sin(az),
                     math.cos(el) * 0.55))
        spawn(end, nd, h * 0.42, 0.05 * h / 5.5, 0)
    clouds.append((end + Vector((0, 0, 0.3)), h * 0.14))
    return all_v, all_f, clouds, base_z

def pine_cloud(center, r, seed):
    rng = random.Random(seed)
    v, f = ico_displaced(r, 2, scale=(1.35, 1.1, 0.42), detail=0.32,
                         seed_off=seed * 0.37)
    out = []
    for (px, py, pz) in v:
        dd = math.hypot(px, py) / (r * 1.35)
        pz -= 0.35 * max(0.0, dd - 0.4) ** 2 * r  # droop at rim
        out.append((px + center.x, py + center.y, pz + center.z))
    return out, f

SakuraSpots = [(10.8, -15.8, 5.2, 101), (22.5, -12.8, 4.7, 102),
               (-8.5, 5.5, 5.5, 103), (3.5, 13.5, 4.6, 104)]
MapleSpots = [(-17.5, 15.5, 3.4, 111), (18.5, 4.5, 3.8, 112), (-6.5, -19.5, 3.2, 113)]
PineSpots = [(-27.5, 7.5, 5.8, 121), (-20.5, -5.5, 4.4, 122)]

def build_vegetation(col):
    path_field()
    rng = random.Random(SEED + 21)
    # ---- sakura
    sak_trunks, sak_blobs = [], []
    for (x, y, h, sd) in SakuraSpots:
        tv, tf, blobs, bz = build_sakura(x, y, h, sd)
        o = make_obj(f"SakuraTrunk{sd}", tv, tf, col=col, mat=MAT["M_Bark"], smooth=True)
        o.location = (x, y, 0)
        sak_trunks.append(o)
        bv, bf = [], []
        for i, (c, br) in enumerate(blobs):
            for off in ((0.4, 0.3, 0.1), (-0.4, 0.25, -0.12)):
                co = c + Vector((off[0] * br, off[1] * br, off[2] * br))
                vv, ff = _blob(br * 0.72, 0.3, (1.35, 1.2, 0.92),
                               seed_off=sd + i * 3.1 + 11)
                base = len(bv)
                for p in vv:
                    bv.append((p[0] + co.x, p[1] + co.y, p[2] + co.z))
                for f in ff:
                    bf.append(tuple(j + base for j in f))
            vv, ff = _blob(br, 0.3, (1.35, 1.2, 0.92), seed_off=sd + i * 3.1)
            base = len(bv)
            for p in vv:
                bv.append((p[0] + c.x, p[1] + c.y, p[2] + c.z))
            for f in ff:
                bf.append(tuple(j + base for j in f))
        ob = make_obj(f"SakuraCanopy{sd}", bv, bf, col=col, mat=MAT["M_Blossom"],
                      smooth=True)
        ob.location = (x, y, 0)
        sak_blobs.append(ob)
    sakura_trunks = join(sak_trunks, "SakuraTrunks")
    sakura_canopy = join(sak_blobs, "SakuraCanopy")
    # ---- maple
    map_trunks, map_fronds = [], []
    for (x, y, h, sd) in MapleSpots:
        tv, tf, fronds, bz = build_maple(x, y, h, sd)
        o = make_obj(f"MapleTrunk{sd}", tv, tf, col=col, mat=MAT["M_Bark"], smooth=True)
        o.location = (x, y, 0)
        map_trunks.append(o)
        bv, bf = [], []
        for i, (c, fr) in enumerate(fronds):
            # wavy disc frond
            seg = 18
            pts = []
            for s in range(seg):
                a = 2 * math.pi * s / seg
                rr = fr * (1 + 0.16 * math.sin(3 * a + i) + 0.09 * math.sin(7 * a + i * 2))
                pts.append((c.x + rr * math.cos(a), c.y + rr * math.sin(a)))
            cxm = sum(p[0] for p in pts) / seg
            cym = sum(p[1] for p in pts) / seg
            base = len(bv)
            bv.append((cxm, cym, c.z + 0.05))
            for s in range(seg):
                px, py = pts[s]
                zoff = 0.10 * fr * (1 - (s % 2) * 0.5) + 0.05 * fr * math.sin(2 * a + i)
                bv.append((px, py, c.z + 0.02 + zoff))
            for s in range(seg):
                bf.append((base, base + 1 + s, base + 1 + (s + 1) % seg))
        ob = make_obj(f"MapleFoliage{sd}", bv, bf, col=col, mat=MAT["M_Maple"],
                      smooth=True)
        ob.location = (x, y, 0)
        map_fronds.append(ob)
    maple_trunks = join(map_trunks, "MapleTrunks")
    maple_foliage = join(map_fronds, "MapleFoliage")
    # ---- pine
    pine_trunks, pine_clouds = [], []
    for (x, y, h, sd) in PineSpots:
        tv, tf, clouds, bz = build_pine(x, y, h, sd)
        o = make_obj(f"PineTrunk{sd}", tv, tf, col=col, mat=MAT["M_Bark"], smooth=True)
        o.location = (x, y, 0)
        pine_trunks.append(o)
        for i, (c, cr) in enumerate(clouds):
            for off in ((0.35, 0.2, 0.05), (-0.3, 0.25, -0.04)):
                c2 = c + Vector((off[0] * cr, off[1] * cr, off[2] * cr))
                vv, ff = pine_cloud(c2, cr * 0.72, sd + i + 7)
                vv = [(px + x, py + y, pz) for (px, py, pz) in vv]
                pine_clouds.append((vv, ff))
            vv, ff = pine_cloud(c, cr, sd + i)
            vv = [(px + x, py + y, pz) for (px, py, pz) in vv]
            pine_clouds.append((vv, ff))
    pine_trunks = join(pine_trunks, "PineTrunks")
    pv, pf = [], []
    for (vv, ff) in pine_clouds:
        base = len(pv)
        pv.extend(vv)
        for f in ff:
            pf.append(tuple(j + base for j in f))
    pine_foliage = make_obj("PineFoliage", pv, pf, col=col, mat=MAT["M_Pine"],
                            smooth=True)
    return dict(sakura_trunks=sakura_trunks, sakura_canopy=sakura_canopy,
                maple_trunks=maple_trunks, maple_foliage=maple_foliage,
                pine_trunks=pine_trunks, pine_foliage=pine_foliage)

def tube_mesh(points, radius, seg=8, angle0=0.0, cap=True):
    """polygon tube through world points with parallel-transport frame."""
    pts = [Vector(p) for p in points]
    n = len(pts)
    tangents = []
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tangents.append(t.normalized())
    # initial normal
    n0 = Vector((0, 0, 1))
    if abs(tangents[0].dot(n0)) > 0.9:
        n0 = Vector((1, 0, 0))
    normals = [n0 - tangents[0] * n0.dot(tangents[0])]
    normals[0].normalize()
    for i in range(1, n):
        axis = normals[i - 1].cross(tangents[i - 1])
        angle = axis.dot(tangents[i])
        if abs(angle) > 1:
            angle = math.pi if angle < 0 else 0.0
        axis = axis.normalized()
        c, s = math.cos(angle), math.sin(angle)
        nr = normals[i - 1] * c + axis.cross(normals[i - 1]) * s + axis * (1 - c) * axis.dot(normals[i - 1])
        normals.append((nr - tangents[i] * nr.dot(tangents[i])).normalized())
    verts, faces = [], []
    for i in range(n):
        up = normals[i]
        side = tangents[i].cross(up).normalized()
        for k in range(seg):
            a = 2 * math.pi * k / seg + angle0
            off = (up * math.cos(a) + side * math.sin(a)) * radius
            verts.append(tuple(pts[i] + off))
    for i in range(n - 1):
        for k in range(seg):
            a0 = i * seg + k
            a1 = i * seg + (k + 1) % seg
            b0 = a0 + seg
            b1 = a1 + seg
            faces.append((a0, a1, b1, b0))
    if cap:
        base = len(verts)
        verts.append(tuple(pts[0]))
        for k in range(seg):
            faces.append((base, k + 1, (k + 1) % seg + 1))
        base = len(verts)
        verts.append(tuple(pts[-1]))
        for k in range(seg):
            i0 = (n - 1) * seg
            faces.append((base, i0 + (k + 1) % seg, i0 + k))
    return verts, faces

def build_bamboo_groves(col):
    rng = random.Random(SEED + 31)
    groves = [(-4.0, 17.0, 4.2, 46), (26.5, 1.5, 3.4, 34)]
    stems, leaves = [], []
    for (gx, gy, gr, cnt) in groves:
        sv, sf = [], []
        lv, lf = [], []
        for i in range(cnt):
            a = rng.uniform(0, 2 * math.pi)
            rr = gr * math.sqrt(rng.random())
            x = gx + rr * math.cos(a)
            y = gy + rr * math.sin(a)
            z = terrain_z_scalar(x, y) - 0.05
            h = rng.uniform(3.1, 5.0)
            lean = rng.uniform(0, 0.14)
            la = rng.uniform(0, 2 * math.pi)
            d = Vector((math.cos(la) * lean, math.sin(la) * lean, 1.0)).normalized()
            r0 = rng.uniform(0.024, 0.042)
            nodes = int(h / 0.42)
            pos = Vector((x, y, z))
            rings = []
            for j in range(nodes + 1):
                t = j / nodes
                r = r0 * (1 - 0.45 * t)
                rings.append((Vector(pos), r))
                if j < nodes:
                    pos = pos + d * (h / nodes)
            # build with node bulges: ring pairs
            up = d
            side = up.cross(Vector((0.3, 1, 0)))
            if side.length < 1e-4:
                side = Vector((1, 0, 0))
            side.normalize()
            nn = up.cross(side).normalized()
            def ring_at(pp, rr):
                out = []
                for s in range(7):
                    aa = 2 * math.pi * s / 7
                    out.append(tuple(pp + (side * math.cos(aa) + nn * math.sin(aa)) * rr))
                return out
            prev_top = None
            for j, (p, r) in enumerate(rings):
                base = len(sv)
                sv.extend(ring_at(p, r))
                sv.extend(ring_at(p + d * 0.045, r * 1.3))
                for s in range(7):
                    s2 = (s + 1) % 7
                    sf.append((base + s, base + s + 1, base + 8 + s2, base + 7 + s2))
                if prev_top is not None:
                    for s in range(7):
                        s2 = (s + 1) % 7
                        sf.append((prev_top + 7 + s, prev_top + 7 + s2, base + s2, base + s))
                if j == 0:
                    cb = len(sv)
                    sv.append(tuple(p))
                    for s in range(7):
                        sf.append((cb, base + s, base + (s + 1) % 7))
                prev_top = base
            ct = len(sv)
            sv.append(tuple(rings[-1][0] + d * 0.045))
            lt = len(sv) - 1
            last_base = prev_top
            for s in range(7):
                sf.append((ct, last_base + 8 + s, last_base + 8 + (s + 1) % 7))
            # leaf spray at top
            top = rings[-1][0] + d * 0.1
            for k in range(rng.randint(10, 15)):
                la2 = rng.uniform(0, 2 * math.pi)
                droop = rng.uniform(0.35, 0.9)
                ld = Vector((math.cos(la2) * droop, math.sin(la2) * droop,
                             -rng.uniform(0.15, 0.5))).normalized()
                lpos = top + ld * 0.12
                length = rng.uniform(0.34, 0.62)
                tip = lpos + ld * length
                sidev = Vector((math.cos(la2 + 1.57), math.sin(la2 + 1.57), 0)) * 0.07
                b = len(lv)
                lv.extend([tuple(lpos - sidev), tuple(lpos + sidev),
                           tuple(tip - sidev * 0.4), tuple(tip + sidev * 0.4)])
                lf.append((b, b + 1, b + 3, b + 2))
        stems.append((sv, sf))
        leaves.append((lv, lf))
    all_s = [tuple(v) for s in stems for v in s[0]]
    all_sf = []
    off = 0
    for s in stems:
        for f in s[1]:
            all_sf.append(tuple(i + off for i in f))
        off += len(s[0])
    all_l = [tuple(v) for s in leaves for v in s[0]]
    all_lf = []
    off = 0
    for s in leaves:
        for f in s[1]:
            all_lf.append(tuple(i + off for i in f))
        off += len(s[0])
    stem_obj = make_obj("BambooStems", all_s, all_sf, col=col,
                        mat=MAT["M_BambooStem"], smooth=True)
    leaf_obj = make_obj("BambooLeaves", all_l, all_lf, col=col,
                        mat=MAT["M_BambooLeaf"], smooth=True)
    return stem_obj, leaf_obj

def build_ferns_grass(col):
    path_field()
    rng = random.Random(SEED + 41)
    fern_b = MeshBuilder()
    # fern spots: near pond edge, bamboo, fences, rocks
    spots = []
    for _ in range(34):
        for _try in range(12):
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(4, 40)
            x, y = rr * math.cos(a), rr * math.sin(a)
            dpond = math.hypot(x - POND_C.x, y - POND_C.y)
            zzen = math.hypot((x - ZEN_C.x) / 5.6, (y - ZEN_C.y) / 4.0)
            pd = min(math.hypot(x - p.x, y - p.y) for p in PATH_DENSE)
            if dpond < 7.5 or dpond > 40 or zzen < 1.2 or pd < 1.7:
                continue
            spots.append((x, y))
            break
    for (x, y) in spots:
        z = terrain_z_scalar(x, y)
        nfr = rng.randint(6, 9)
        for fi in range(nfr):
            az = rng.uniform(0, 2 * math.pi)
            length = rng.uniform(0.4, 0.75)
            elev = rng.uniform(0.35, 0.75)
            dirv = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev),
                           math.sin(elev) * 0.8))
            # rib points
            rib = []
            for t in range(5):
                tt = t / 4
                p = Vector((x, y, z + 0.03)) + dirv * length * tt
                p.z += 0.18 * math.sin(math.pi * tt * 0.85) * length
                rib.append(p)
            for t in range(4):
                p0, p1 = rib[t], rib[t + 1]
                sidev = p1 - p0
                sidev = Vector((-sidev.y, sidev.x, 0)).normalized() * 0.05 * (1 - t * 0.18)
                # two leaflet triangles each side
                for sgn in (1, -1):
                    b = len(fern_b.verts)
                    mid = (p0 + p1) * 0.5 + sidev * sgn * 0.5
                    tip = mid + sidev * sgn * 0.5 + Vector((0, 0, -0.02))
                    fern_b.verts.append(tuple(p0))
                    fern_b.verts.append(tuple(mid))
                    fern_b.verts.append(tuple(tip))
                    fern_b.verts.append(tuple(p1))
                    fern_b.faces.append((b, b + 1, b + 2, b + 3))
    fern = make_obj("Ferns", fern_b.verts, fern_b.faces, col=col,
                    mat=MAT["M_Foliage"], smooth=True)
    # grass tufts
    grass_b = MeshBuilder()
    placed = 0
    for _ in range(2600):
        if placed >= 240:
            break
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(2, 42)
        x, y = rr * math.cos(a), rr * math.sin(a)
        dpond = math.hypot(x - POND_C.x, y - POND_C.y)
        zzen = math.hypot((x - ZEN_C.x) / 5.6, (y - ZEN_C.y) / 4.0)
        pd = min(math.hypot(x - p.x, y - p.y) for p in PATH_DENSE)
        if dpond < 7.2 or dpond > 44 or zzen < 1.25 or pd < 1.5:
            continue
        z = terrain_z_scalar(x, y)
        for bi in range(rng.randint(8, 12)):
            bx = x + rng.uniform(-0.11, 0.11)
            by = y + rng.uniform(-0.11, 0.11)
            az = rng.uniform(0, 2 * math.pi)
            h = rng.uniform(0.12, 0.30)
            bend = rng.uniform(0.03, 0.09)
            bx2 = bx + math.cos(az) * bend
            by2 = by + math.sin(az) * bend
            w = 0.006
            sdx, sdy = -math.sin(az) * w, math.cos(az) * w
            b = len(grass_b.verts)
            grass_b.verts.extend([
                (bx - sdx, by - sdy, z), (bx + sdx, by + sdy, z),
                (bx2 - sdx * 0.5, by2 - sdy * 0.5, z + h * 0.7),
                (bx2 + sdx * 0.5, by2 + sdy * 0.5, z + h * 0.7),
                (bx2, by2, z + h),
            ])
            grass_b.faces.extend([(b, b + 1, b + 3, b + 2), (b + 2, b + 3, b + 4)])
        placed += 1
    grass = make_obj("Grass", grass_b.verts, grass_b.faces, col=col,
                     mat=MAT["M_Foliage"], smooth=True)
    return fern, grass

def build_distant(col):
    rng = random.Random(SEED + 51)
    # tree line
    tv, tf = [], []
    for i in range(42):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(46, 55)
        x, y = rr * math.cos(a), rr * math.sin(a)
        z = terrain_z_scalar(x, y)
        h = rng.uniform(2.2, 4.2)
        r = rng.uniform(1.2, 2.4)
        v, f = cyl_profile(0.09, 0.06, h * 0.5, 6, cap=False)
        base = len(tv)
        for p in v:
            tv.append((p[0] + x, p[1] + y, p[2] + z))
        for ff in f:
            tf.append(tuple(j + base for j in ff))
        vv, ff = ico_displaced(r, 2, scale=(1.0, 1.0, 0.8), detail=0.4,
                               seed_off=i * 1.3)
        base = len(tv)
        for p in vv:
            tv.append((p[0] + x, p[1] + y, p[2] + z + h * 0.72))
        for ff in ff:
            tf.append(tuple(j + base for j in ff))
    trees = make_obj("DistantTrees", tv, tf, col=col, mat=MAT["M_Distant"],
                     smooth=True)
    # hill rings
    def hill_ring(r0, r1, z0, z1, seg_r, seg_a, mat, zvar, south_drop=0.55):
        v, f = [], []
        for i in range(seg_r + 1):
            r = r0 + (r1 - r0) * i / seg_r
            for j in range(seg_a):
                a = 2 * math.pi * j / seg_a
                x = r * math.cos(a)
                y = r * math.sin(a)
                m = 0.5 + 0.5 * math.sin(a)          # 0 south -> 1 north
                z1m = z1 * (south_drop + (1 - south_drop) * m)
                z = lerp(z0, z1m, i / seg_r) + \
                    zvar * fbm((x * 0.025, y * 0.025, 0.0), 3, 2.0, 0.5)
                v.append((x, y, z))
                f.append((i, j))
        for i in range(seg_r):
            for j in range(seg_a):
                a = i * seg_a + j
                b = i * seg_a + (j + 1) % seg_a
                c = (i + 1) * seg_a + (j + 1) % seg_a
                d = (i + 1) * seg_a + j
                v2 = []
                for idx in (a, b, c, d):
                    ii = idx // seg_a
                    jj = idx % seg_a
                    r = r0 + (r1 - r0) * ii / seg_r
                    aa = 2 * math.pi * jj / seg_a
                    x = r * math.cos(aa)
                    y = r * math.sin(aa)
                    m = 0.5 + 0.5 * math.sin(aa)
                    z1m = z1 * (south_drop + (1 - south_drop) * m)
                    z = lerp(z0, z1m, ii / seg_r) + \
                        zvar * fbm((x * 0.025, y * 0.025, 0.0), 3, 2.0, 0.5)
                    v2.append((x, y, z))
                base = len(v)
                v.extend(v2)
                f2 = (base, base + 1, base + 2, base + 3)
                f.append(f2)
        return make_obj("Hills", v, f, col=col, mat=mat, smooth=True)
    hills1 = hill_ring(58, 125, 3.2, 15.5, 10, 96, MAT["M_Distant"], 3.2)
    hills1.name = "DistantHills1"
    hills2 = hill_ring(120, 280, 9.0, 34.0, 8, 96, MAT["M_DistantFar"], 7.0,
                       south_drop=0.7)
    hills2.name = "DistantHills2"
    return trees, hills1, hills2

# ----------------------------------------------------------------------------- pond features
def build_waterfall(col):
    # sheet: curved plane from ledge edge into pond
    nx, nz = 12, 16
    verts, uv, faces = [], [], []
    for iz in range(nz + 1):
        t = iz / nz
        yc = -3.02 - 0.78 * (t ** 1.25)
        zc = 0.235 + 0.74 * ((1 - t) ** 1.95)
        w = 0.75 - 0.18 * t
        for ix in range(nx + 1):
            u = ix / nx
            x = 11.5 + (u - 0.5) * 2 * w
            z = zc + 0.018 * math.sin(u * 9 + t * 14) * math.sin(t * 20 + 1.0)
            y = yc + 0.05 * math.sin(u * math.pi) * t
            verts.append((x, y, z))
            uv.append((u, 1.0 - t))
    for iz in range(nz):
        for ix in range(nx):
            a = iz * (nx + 1) + ix
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    sheet = make_obj("WaterfallSheet", verts, faces, col=col,
                     mat=MAT["M_Waterfall"], smooth=True, uv=uv)
    # foam at plunge pool
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24,
                          radius1=0.16, radius2=0.16, depth=1.5)
    me = bpy.data.meshes.new("foam")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    foam = bpy.data.objects.new("Foam", me)
    col.objects.link(foam)
    foam.location = (11.5, -3.62, POND_WL + 0.01)
    foam.scale = (1.15, 0.85, 0.10)
    foam.data.materials.append(MAT["M_Foam"])
    return sheet, foam

def build_lilies(col):
    rng = random.Random(SEED + 61)
    pads_v, pads_f = [], []
    flowers_v, flowers_f = [], []
    clusters = [((8.6, -11.6), 1.5, 6), ((16.4, -6.6), 1.1, 4)]
    fi = 0
    for (cx, cy), cr, cnt in clusters:
        for i in range(cnt):
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(0.15, cr)
            x = cx + rr * math.cos(a)
            y = cy + rr * math.sin(a)
            r = rng.uniform(0.11, 0.22)
            notch = rng.uniform(0, 2 * math.pi)
            notch_w = 0.5
            seg = 22
            base = len(pads_v)
            pads_v.append((x, y, POND_WL + 0.012))
            for s in range(seg):
                aa = 2 * math.pi * s / seg
                if abs((aa - notch + math.pi) % (2 * math.pi) - math.pi) < notch_w / 2:
                    rr2 = r * 0.15
                else:
                    rr2 = r
                z = POND_WL + 0.012 + 0.02 * (rr2 / r) ** 2
                pads_v.append((x + rr2 * math.cos(aa), y + rr2 * math.sin(aa), z))
            for s in range(seg):
                pads_f.append((base, base + 1 + s, base + 1 + (s + 1) % seg))
        # flowers on a couple of pads
        for i in range(min(2, cnt)):
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(0.2, cr * 0.8)
            x = cx + rr * math.cos(a)
            y = cy + rr * math.sin(a)
            vv, ff = ico_displaced(0.035, 1, scale=(1, 1, 0.8), detail=0.3,
                                   seed_off=fi)
            base = len(flowers_v)
            for p in vv:
                flowers_v.append((p[0] + x, p[1] + y, p[2] + POND_WL + 0.045))
            for f in ff:
                flowers_f.append(tuple(j + base for j in f))
            fi += 1
    pads = make_obj("LilyPads", pads_v, pads_f, col=col, mat=MAT["M_Lily"],
                    smooth=True)
    flowers = make_obj("LilyFlowers", flowers_v, flowers_f, col=col,
                       mat=MAT["M_LilyFlower"], smooth=True)
    return pads, flowers

KOI_COLORS = [
    ("white", (0.93, 0.91, 0.87), (0.88, 0.33, 0.05), False),
    ("orange", (0.85, 0.30, 0.05), (0.93, 0.90, 0.85), False),
    ("black-spots", (0.93, 0.91, 0.87), (0.05, 0.05, 0.05), True),
    ("hi", (0.62, 0.08, 0.05), (0.45, 0.05, 0.035), False),
    ("golden", (0.87, 0.62, 0.16), (0.75, 0.48, 0.10), False),
    ("triple", (0.93, 0.91, 0.87), (0.85, 0.30, 0.06), True),
]

def build_koi(col):
    rng = random.Random(SEED + 71)
    bodies, tails = [], []
    for i in range(6):
        name, c_back, c_spot, spotted = KOI_COLORS[i]
        L = rng.uniform(0.44, 0.62)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=1.0)
        for v in bm.verts:
            x, y, z = v.co
            # taper toward nose (+x) and tail (-x)
            taper = 1.0
            if x > 0.35:
                taper *= max(0.12, 1.0 - (x - 0.35) * 1.15)
            elif x < -0.55:
                taper *= max(0.10, 1.0 - (-(x) - 0.55) * 1.5)
            v.co = Vector((x * L * 0.5, y * L * 0.185 * taper, z * L * 0.155 * taper))
        me = bpy.data.meshes.new(f"koi{i}")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        ca = me.color_attributes.new(name="KoiPaint", type="FLOAT_COLOR",
                                     domain="POINT")
        for pidx, p in enumerate(me.polygons):
            for vidx in p.vertices:
                co = me.vertices[vidx].co
                c = c_back if co.z > 0.012 * L else (
                    (0.93, 0.91, 0.87) if name != "orange" and name != "hi"
                    and name != "golden" else (0.96, 0.92, 0.82))
                if spotted and co.z > -0.02 * L:
                    n = fbm((co.x * 9 + i * 13, co.y * 9, co.z * 9), 2, 2.2, 0.5)
                    if n > 0.28:
                        c = c_spot
                ca.data[vidx].color = c + (1.0,) if len(c) == 3 else c
        body = bpy.data.objects.new(f"Koi{i}_Body", me)
        col.objects.link(body)
        body.data.materials.append(MAT["M_Koi"])
        # tail fin
        bm = bmesh.new()
        seg = 10
        verts = []
        verts.append(bm.verts.new((0, 0, 0)))
        ring = []
        for s in range(seg):
            a = 2 * math.pi * s / seg
            w = L * 0.16 * (0.55 + 0.45 * math.sin(a * 2 + 0.5))
            ring.append(bm.verts.new((-L * 0.26, math.cos(a) * w,
                                      math.sin(a) * w * 0.35)))
        for s in range(seg):
            bm.faces.new([verts[0], ring[s], ring[(s + 1) % seg]])
        me2 = bpy.data.meshes.new(f"koit{i}")
        bm.to_mesh(me2)
        bm.free()
        for p in me2.polygons:
            p.use_smooth = True
        ca2 = me2.color_attributes.new(name="KoiPaint", type="FLOAT_COLOR",
                                       domain="POINT")
        for d in ca2.data:
            d.color = c_back + (1.0,)
        tail = bpy.data.objects.new(f"Koi{i}_Tail", me2)
        col.objects.link(tail)
        tail.data.materials.append(MAT["M_KoiFin"])
        tail.location = (0.5 * L - 0.16 * L, 0, 0.01 * L)
        bodies.append(body)
        tails.append(tail)
    lengths = [0.44 + 0.18 * (0.5 + math.sin(i * 2.1)) for i in range(6)]
    for i, (b, t) in enumerate(zip(bodies, tails)):
        L = lengths[i]
        x = POND_C.x + rng.uniform(-3.2, 3.2)
        y = POND_C.y + rng.uniform(-2.4, 2.4)
        th = math.atan2(y - POND_C.y, x - POND_C.x)
        if math.hypot(x - POND_C.x, y - POND_C.y) > pond_r(th) - 1.2:
            x, y = POND_C.x + 1.5, POND_C.y + 1.0
        rot = rng.uniform(0, 2 * math.pi)
        b.location = (x, y, POND_WL - 0.14)
        b.rotation_euler = (0, 0, rot)
        off = Matrix.Rotation(rot, 3, 'Z').to_4x4() @ Vector((0.34 * L, 0, 0.01 * L))
        t.location = Vector((x, y, POND_WL - 0.14)) + off
        t.rotation_euler = (0, 0, rot)
    return bodies, tails, lengths

def build_bridge(col):
    A = Vector((9.0, -16.5, 0))
    B = Vector((19.0, -14.8, 0))
    ang = math.atan2(B.y - A.y, B.x - A.x)
    Lc = (B - A).length
    M = Matrix.Translation(A) @ Matrix.Rotation(ang, 3, 'Z').to_4x4()
    arch_h = 1.25
    def z_of(t):
        return 0.12 + arch_h * math.sin(math.pi * t) ** 0.9
    deck_b = MeshBuilder()
    n_planks = 30
    for i in range(n_planks):
        t0 = i / n_planks
        t1 = (i + 1) / n_planks
        t = (t0 + t1) / 2
        x = Lc * t
        z = z_of(t)
        dz = (z_of(t + 0.004) - z_of(t - 0.004)) / 0.008
        tilt = -math.atan2(dz, 1.0)
        v, f = box_verts(0.19, 0.56, 0.055, z0=-0.0275)
        mm = Matrix.Translation((x, 0, z)) @ Matrix.Rotation(tilt, 3, 'Y').to_4x4()
        deck_b.add_m(v, f, mm)
    deck = make_obj("BridgeDeck", deck_b.verts, deck_b.faces, col=col,
                    mat=MAT["M_Wood"])
    # support beams (2, under deck)
    beam_objs = []
    for sgn in (1, -1):
        pts = []
        for i in range(25):
            t = i / 24
            pts.append((Lc * t, sgn * 0.34, z_of(t) - 0.11))
        v, f = tube_mesh(pts, 0.05, 4, math.pi / 4)
        beam_objs.append((v, f))
    # rails
    rail_objs = []
    for sgn in (1, -1):
        for hz, rr in ((0.80, 0.034), (0.42, 0.027)):
            pts = [(Lc * (0.015 + 0.97 * i / 24), sgn * 0.555,
                    z_of(0.015 + 0.97 * i / 24) + hz) for i in range(25)]
            v, f = tube_mesh(pts, rr, 4, math.pi / 4)
            rail_objs.append((v, f))
    post_b = MeshBuilder()
    for sgn in (1, -1):
        n_posts = 11
        for i in range(n_posts):
            t = 0.02 + 0.96 * i / (n_posts - 1)
            x = Lc * t
            z = z_of(t)
            dz = (z_of(t + 0.004) - z_of(t - 0.004)) / 0.008
            tilt = -math.atan2(dz, 1.0)
            v, f = box_verts(0.028, 0.028, 0.78, z0=0.03)
            mm = Matrix.Translation((x, sgn * 0.555, z)) @ Matrix.Rotation(tilt, 3, 'Y').to_4x4()
            post_b.add_m(v, f, mm)
    posts = make_obj("BridgePosts", post_b.verts, post_b.faces, col=col,
                     mat=MAT["M_Vermilion"])
    rail_b = MeshBuilder()
    for (v, f) in rail_objs:
        rail_b.add(v, f)
    rails = make_obj("BridgeRails", rail_b.verts, rail_b.faces, col=col,
                     mat=MAT["M_Vermilion"], smooth=True)
    beam_b = MeshBuilder()
    for (v, f) in beam_objs:
        beam_b.add(v, f)
    beams = make_obj("BridgeBeams", beam_b.verts, beam_b.faces, col=col,
                     mat=MAT["M_Wood"], smooth=True)
    # stone abutments
    ab_b = MeshBuilder()
    for (xe, we, de, hh) in ((-0.35, 0.85, 0.75, 0.55), (Lc + 0.35, 0.85, 0.75, 0.55)):
        v, f = box_verts(we / 2, de / 2, hh, z0=-0.25)
        ab_b.add_m(v, f, Matrix.Translation((xe, 0, 0)))
    abut = make_obj("BridgeAbutments", ab_b.verts, ab_b.faces, col=col,
                    mat=MAT["M_Stone"])
    for ob in (deck, posts, rails, beams, abut):
        ob.matrix_world = M @ ob.matrix_world
    return deck, posts, rails, beams, abut

# ----------------------------------------------------------------------------- props
def build_lantern(x, y, scale, seed):
    rng = random.Random(seed)
    z0 = terrain_z_scalar(x, y) - 0.05
    b = MeshBuilder()
    flame_pts = []
    # base
    v, f = box_verts(0.30, 0.30, 0.16, z0=0.0)
    b.add_m(v, f, Matrix.Scale(scale, 4))
    v, f = box_verts(0.24, 0.24, 0.14, z0=0.16 * scale)
    b.add_m(v, f, Matrix.Scale(scale, 4))
    # post
    v, f = cyl_profile(0.085, 0.075, 0.62, 10)
    b.add_m(v, f, Matrix.Translation((0, 0, 0.30 * scale)))
    # fire box frame
    fz = 0.30 * scale + 0.62
    for sxc in (1, -1):
        for syc in (1, -1):
            v, f = box_verts(0.035, 0.035, 0.26, z0=fz,
                             cx=sxc * 0.24, cy=syc * 0.24)
            b.add_m(v, f, Matrix.Scale(scale, 4))
    for sgn in (1, -1):
        for (hx, hy, cx, cy) in ((0.27, 0.03, 0, sgn * 0.27),
                                  (0.03, 0.27, sgn * 0.27, 0)):
            v, f = box_verts(hx, hy, 0.035, z0=fz, cx=cx, cy=cy)
            b.add_m(v, f, Matrix.Scale(scale, 4))
            v, f = box_verts(hx, hy, 0.035, z0=fz + 0.26, cx=cx, cy=cy)
            b.add_m(v, f, Matrix.Scale(scale, 4))
    # roof (mini curved)
    A, B, H, lift = 0.52, 0.07, 0.20, 0.075
    n = 20
    for i in range(n + 1):
        for j in range(n + 1):
            px = -A + 2 * A * i / n
            py = -A + 2 * A * j / n
            ax, ay = abs(px) / A, abs(py) / A
            d = (ax ** SQ + ay ** SQ) ** (1 / SQ)
            if d > 0.98:
                continue
            u = 0.0 if d <= B / A else min(1.0, (d - B / A) / (1 - B / A))
            z = fz + 0.30 + H * (1 - u ** 1.5) + lift * (u ** 1.3) * (ax * ay) ** 3
            b.add([(px, py, z)], [])
    # faces for roof (masked grid)
    grid = {}
    i2 = 0
    pts2 = []
    for i in range(n + 1):
        for j in range(n + 1):
            px = -A + 2 * A * i / n
            py = -A + 2 * A * j / n
            ax, ay = abs(px) / A, abs(py) / A
            d = (ax ** SQ + ay ** SQ) ** (1 / SQ)
            if d > 0.98:
                pts2.append(None)
                continue
            u = 0.0 if d <= B / A else min(1.0, (d - B / A) / (1 - B / A))
            z = fz + 0.30 + H * (1 - u ** 1.5) + lift * (u ** 1.3) * (ax * ay) ** 3
            pts2.append((px, py, z))
    for i in range(n):
        for j in range(n):
            i00 = pts2[i * (n + 1) + j]
            i10 = pts2[i * (n + 1) + j + 1]
            i01 = pts2[(i + 1) * (n + 1) + j]
            i11 = pts2[(i + 1) * (n + 1) + j + 1]
            if None in (i00, i10, i01, i11):
                continue
            base = len(b.verts)
            b.verts.extend([i00, i10, i11, i01])
            b.faces.append((base, base + 1, base + 2, base + 3))
    # roof lip + jewel
    v, f = box_verts(A - 0.02, A - 0.02, 0.05, z0=fz + 0.285)
    b.add_m(v, f, Matrix.Scale(scale, 4))
    zjew = fz + 0.30 + H + 0.10
    vv, ff = ico_displaced(0.075, 2, scale=(1, 1, 1.15), detail=0.15,
                           seed_off=seed)
    base = len(b.verts)
    for p in vv:
        b.verts.append((p[0] * scale, p[1] * scale, p[2] * scale + zjew))
    for f2 in ff:
        b.faces.append(tuple(k + base for k in f2))
    flame_z = fz + 0.13
    flame_pts.append((x, y, z0 + flame_z * scale))
    ob = make_obj("Lantern", b.verts, b.faces, mat=MAT["M_Stone"], smooth=True)
    ob.location = (x, y, z0)
    return ob, flame_pts

def build_lanterns(col):
    spots = [(-16.5, -15.2, 1.55, 1), (-7.8, -11.4, 1.35, 2),
             (7.6, -5.0, 1.45, 3), (19.5, -8.2, 1.6, 4), (-14.8, 7.6, 1.3, 5)]
    objs, flames = [], []
    for (x, y, s, sd) in spots:
        ob, fp = build_lantern(x, y, s, sd)
        col.objects.link(ob)
        objs.append(ob)
        flames.extend(fp)
    lan = join(objs, "Lanterns")
    flame_objs = []
    for i, (fx, fy, fz) in enumerate(flames):
        vv, ff = ico_displaced(0.055, 2, scale=(0.8, 0.8, 1.2), detail=0.3,
                               seed_off=i)
        o = make_obj(f"Flame{i}", vv, ff, col=col, mat=MAT["M_Flame"],
                     smooth=True)
        o.location = (fx, fy, fz)
        flame_objs.append(o)
    return lan, flame_objs

def build_torii(col):
    x, y = -24.5, -17.0
    z0 = terrain_z_scalar(x, y)
    ang = math.atan2(4.5, 6.5)
    b = MeshBuilder()
    M = Matrix.Translation((x, y, z0)) @ Matrix.Rotation(ang, 3, 'Z').to_4x4()
    bc = MeshBuilder()
    # stone bases
    for sgn in (1, -1):
        v, f = box_verts(0.28, 0.28, 0.42)
        b.add_m(v, f, Matrix.Translation((sgn * 1.95, 0, 0)))
    # pillars
    for sgn in (1, -1):
        v, f = cyl_profile(0.115, 0.10, 4.35, 14)
        b.add_m(v, f, Matrix.Translation((sgn * 1.95, 0, 0.40)))
    # nuki (lower beam)
    v, f = box_verts(2.15, 0.09, 0.15, z0=3.10)
    b.add(v, f)
    # gakuzuka
    v, f = box_verts(0.10, 0.09, 0.55, z0=3.22)
    b.add(v, f)
    # shimaki + kasagi (curved, segmented)
    segs = 9
    for i in range(segs):
        t0, t1 = i / segs, (i + 1) / segs
        tt = (t0 + t1) / 2
        x0 = lerp(-2.85, 2.85, t0)
        x1 = lerp(-2.85, 2.85, t1)
        lift = 0.16 * (abs(tt) / 1.0) ** 2
        # shimaki
        v, f = box_verts((x1 - x0) / 2, 0.14, 0.17,
                         z0=3.95 + lift - 0.02)
        mm = Matrix.Translation(((x0 + x1) / 2, 0, 0))
        b.add_m(v, f, mm)
        # kasagi main
        v, f = box_verts((x1 - x0) / 2, 0.21, 0.30, z0=4.12 + lift)
        b.add_m(v, f, mm)
        # kasagi cap (black capstone, slightly wider, angled)
        v, f = box_verts((x1 - x0) / 2 + 0.03, 0.27, 0.10, z0=4.42 + lift)
        tilt = 0.10 * math.copysign(1, tt + 0.001)
        mm2 = Matrix.Translation(((x0 + x1) / 2, 0, 0)) @ \
            Matrix.Rotation(tilt, 3, 'Y').to_4x4()
        bc.add_m(v, f, mm2)
    ob = make_obj("Torii", b.verts, b.faces, mat=MAT["M_Vermilion"])
    obcap = make_obj("ToriiCap", bc.verts, bc.faces, mat=MAT["M_LacquerBlack"])
    col.objects.link(ob)
    col.objects.link(obcap)
    ob.matrix_world = M @ ob.matrix_world
    obcap.matrix_world = M @ obcap.matrix_world
    return ob

def build_fences(col):
    rng = random.Random(SEED + 81)
    b = MeshBuilder()
    runs = [
        (Vector((-22, 19.5)), Vector((14, 21.5))),
        (Vector((25.5, 17)), Vector((27.5, -13))),
    ]
    for p0, p1 in runs:
        L = (p1 - p0).length
        d = (p1 - p0).normalized()
        side = Vector((-d.y, d.x, 0))
        n_posts = int(L / 0.85)
        post_pts = []
        for i in range(n_posts + 1):
            t = i / n_posts
            p = p0 + d * L * t
            z = terrain_z_scalar(p.x, p.y)
            post_pts.append((Vector((p.x, p.y, z)), z))
        for i in range(n_posts + 1):
            p, z = post_pts[i]
            v, f = box_verts(0.04, 0.04, 0.74, z0=z - 0.05, cx=p.x, cy=p.y)
            b.add(v, f)
        for hz in (0.55, 0.32):
            for i in range(n_posts):
                p0q, z0q = post_pts[i]
                p1q, z1q = post_pts[i + 1]
                mid = (p0q + p1q) * 0.5
                zm = (z0q + z1q) * 0.5
                seg_len = (p1q - p0q).length
                v, f = box_verts(seg_len / 2, 0.018, 0.035, z0=zm + hz - 0.018,
                                 cx=mid.x, cy=mid.y)
                b.add_m(v, f, Matrix.Rotation(math.atan2(p1q.y - p0q.y,
                                                         p1q.x - p0q.x), 3, 'Z'))
    ob = make_obj("Fences", b.verts, b.faces, mat=MAT["M_Fence"])
    col.objects.link(ob)
    return ob

def build_rocks(col):
    rng = random.Random(SEED + 91)
    mossy, plain = [], []
    def rock_at(x, y, sx, sy, sz, mossy_flag, i):
        v, f = ico_displaced(1.0, 3 if max(sx, sy) > 1.0 else 2,
                             scale=(sx, sy, sz), detail=0.42, seed_off=i * 2.7)
        z = terrain_z_scalar(x, y)
        ob = make_obj(f"Rock{i}", v, f,
                      mat=MAT["M_RockMoss"] if mossy_flag else MAT["M_Stone"],
                      smooth=True)
        ob.location = (x, y, z + sz * 0.35)
        ob.rotation_euler = (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1),
                             rng.uniform(0, 2 * math.pi))
        (mossy if mossy_flag else plain).append(ob)
    # pond shoreline
    for i in range(20):
        a = rng.uniform(0, 2 * math.pi)
        R = pond_r(a)
        x = POND_C.x + (R + rng.uniform(0.1, 1.1)) * math.cos(a)
        y = POND_C.y + (R + rng.uniform(0.1, 1.1)) * math.sin(a)
        s = rng.uniform(0.25, 0.85)
        rock_at(x, y, s, s * 0.85, s * 0.62, rng.random() < 0.6, i)
    # waterfall ledge + plunge
    for i in range(10):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(0.4, 2.6)
        x = LEDGE_C.x + rr * math.cos(a)
        y = LEDGE_C.y + rr * math.sin(a)
        if math.hypot(x - POND_C.x, y - POND_C.y) < pond_r(math.atan2(y - POND_C.y, x - POND_C.x)) + 0.2:
            continue
        s = rng.uniform(0.35, 1.0)
        rock_at(x, y, s, s * 0.9, s * 0.6, True, 40 + i)
    for i in range(5):
        a = rng.uniform(-2.2, -0.9)
        x = 11.5 + rng.uniform(-1.2, 1.2)
        y = -3.4 + rng.uniform(-0.8, 0.4)
        s = rng.uniform(0.3, 0.7)
        rock_at(x, y, s, s * 0.8, s * 0.55, rng.random() < 0.5, 60 + i)
    # zen garden boulders (align with gravel ring centers)
    rock_at(-15.6, 9.6, 0.75, 0.65, 0.85, True, 80)
    rock_at(-10.6, 13.1, 0.55, 0.5, 0.6, True, 81)
    rock_at(-13.4, 8.9, 0.42, 0.4, 0.48, True, 82)
    # scattered
    for i in range(14):
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(7, 38)
        x = rr * math.cos(a)
        y = rr * math.sin(a)
        dpond = math.hypot(x - POND_C.x, y - POND_C.y)
        zzen = math.hypot((x - ZEN_C.x) / 5.6, (y - ZEN_C.y) / 4.0)
        pd = min(math.hypot(x - p.x, y - p.y) for p in PATH_DENSE)
        if dpond < 8.0 or zzen < 1.3 or pd < 1.6:
            continue
        s = rng.uniform(0.3, 1.6)
        rock_at(x, y, s, s * 0.9, s * 0.65, rng.random() < 0.55, 100 + i)
    m = join(mossy, "RocksMoss")
    p = join(plain, "RocksPlain")
    return m, p

def build_tsubo(col):
    x, y = -14.2, -15.2
    z = terrain_z_scalar(x, y)
    b = MeshBuilder()
    v, f = cyl_profile(0.42, 0.5, 0.24, 16)
    b.add(v, f)
    v, f = cyl_profile(0.40, 0.46, 0.05, 16)
    b.add_m(v, f, Matrix.Translation((0, 0, 0.235)))
    # spout
    v, f = cyl_profile(0.05, 0.04, 0.2, 8)
    b.add_m(v, f, Matrix.Translation((0.45, 0, 0.16)) @
            Matrix.Rotation(math.pi / 2, 3, 'Y').to_4x4())
    ob = make_obj("Tsubo", b.verts, b.faces, mat=MAT["M_Stone"], smooth=True)
    col.objects.link(ob)
    ob.location = (x, y, z - 0.05)
    # water disc inside
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=False, segments=16,
                            radius=0.34)
    me = bpy.data.meshes.new("tsubowater")
    bm.to_mesh(me)
    bm.free()
    wo = bpy.data.objects.new("TsuboWater", me)
    col.objects.link(wo)
    wo.location = (x, y, z + 0.19)
    wo.data.materials.append(MAT["M_Water"])
    return ob, wo

def build_ground_petals(col):
    rng = random.Random(SEED + 101)
    b = MeshBuilder()
    sak = [Vector((x, y, 0)) for (x, y, h, sd) in SakuraSpots]
    for i in range(2200):
        r = rng.random()
        if r < 0.62:
            s = sak[rng.randint(0, len(sak) - 1)]
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(0.3, 3.0)
            x = s.x + rr * math.cos(a)
            y = s.y + rr * math.sin(a)
        elif r < 0.80:
            p = rng.choice(PATH_DENSE)
            x = p.x + rng.uniform(-1.2, 1.2)
            y = p.y + rng.uniform(-1.2, 1.2)
        else:
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(2, 36)
            x = rr * math.cos(a)
            y = rr * math.sin(a)
        dpond = math.hypot(x - POND_C.x, y - POND_C.y)
        th = math.atan2(y - POND_C.y, x - POND_C.x)
        on_water = dpond < pond_r(th) * 0.92 and rng.random() < 0.18
        z = POND_WL + 0.005 if on_water else terrain_z_scalar(x, y) + 0.012
        s = rng.uniform(0.045, 0.085)
        az = rng.uniform(0, 2 * math.pi)
        tilt = rng.uniform(-0.25, 0.25)
        c = math.cos(az)
        sn = math.sin(az)
        v1 = Vector((x - c * s, y - sn * s, z))
        v2 = Vector((x + c * s, y + sn * s, z))
        v3 = Vector((x + sn * s, y - c * s, z))
        v4 = Vector((x - sn * s, y + c * s, z))
        base = len(b.verts)
        b.verts.extend([tuple(v1), tuple(v2), tuple(v3), tuple(v4)])
        b.faces.append((base, base + 1, base + 2, base + 3))
    ob = make_obj("GroundPetals", b.verts, b.faces, mat=MAT["M_Petal"])
    col.objects.link(ob)
    return ob

# ----------------------------------------------------------------------------- lighting
def build_lighting():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = 'HOSEK_WILKIE'
    sky.sun_elevation = math.radians(21.0)
    sky.sun_rotation = math.radians(25.0)
    sky.turbidity = 4.5
    sky.sun_intensity = 1.0
    sky.sun_disc = False
    sky.altitude = 120
    sky.air_density = 1.6
    sky.aerosol_density = 4.0
    sky.ozone_density = 1.4
    sky.ground_albedo = 0.22
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.85
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    # sun
    sun_data = bpy.data.lights.new("Sun", 'SUN')
    sun_data.energy = 5.6
    sun_data.color = (1.0, 0.78, 0.50)
    sun_data.angle = math.radians(1.6)
    sun = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun)
    # sun low in the SW, raking warm light across the garden
    sun.rotation_euler = (math.radians(69.0), 0.0, math.radians(-25.0))
    # fill (soft cool bounce from NE)
    fill_data = bpy.data.lights.new("Fill", 'AREA')
    fill_data.energy = 550
    fill_data.color = (0.75, 0.83, 1.0)
    fill_data.size = 40
    fill = bpy.data.objects.new("Fill", fill_data)
    scene.collection.objects.link(fill)
    fill.location = (38, -6, 26)
    tgt = Vector((0, 0, 4)) - fill.location
    fill.rotation_euler = tgt.to_track_quat('-Z', 'Y').to_euler()

def scene_settings():
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 128
    scene.cycles.use_denoising = True
    try:
        cp = bpy.context.preferences.addons['cycles'].preferences
        cp.compute_device_type = 'METAL'
        for d in cp.devices:
            d.use = True
        scene.cycles.device = 'GPU'
    except Exception as e:
        print("GPU setup failed, using CPU:", e)
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'Filmic'
    scene.view_settings.look = 'Medium High Contrast'
    scene.render.image_settings.file_format = 'PNG'
    # shadow softness
    scene.cycles.max_bounces = 6
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4
    # hero camera
    cd = bpy.data.cameras.new("HeroCam")
    cd.lens = 40
    cam = bpy.data.objects.new("HeroCam", cd)
    scene.collection.objects.link(cam)
    cam.location = (-27.5, -24.5, 3.4)
    look = Vector((2.0, 3.0, 4.5)) - cam.location
    cam.rotation_euler = look.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam

# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    clear_scene()
    make_petal_image()
    build_materials()
    root = bpy.context.scene.collection
    col_terrain = new_col("Terrain")
    col_pagoda = new_col("Pagoda")
    col_veg = new_col("Vegetation")
    col_pond = new_col("Pond")
    col_props = new_col("Props")
    print("materials + petal texture ok")
    terrain, Z, xs = build_terrain(col_terrain)
    print("terrain ok")
    water = build_pond_water(col_pond)
    gravel, zen_rocks = build_gravel(col_terrain)
    stones = build_path_stones(col_terrain)
    print("pond water, gravel, path stones ok")
    pag = build_pagoda(col_pagoda)
    print("pagoda ok")
    veg = build_vegetation(col_veg)
    print("trees ok")
    bstem, bleaf = build_bamboo_groves(col_veg)
    fern, grass = build_ferns_grass(col_veg)
    dtrees, hills1, hills2 = build_distant(col_veg)
    print("bamboo/ferns/grass/distant ok")
    wf_sheet, foam = build_waterfall(col_pond)
    pads, flowers = build_lilies(col_pond)
    koi_b, koi_t, koi_l = build_koi(col_pond)
    bridge = build_bridge(col_pond)
    print("pond features ok")
    lanterns, flames = build_lanterns(col_props)
    torii = build_torii(col_props)
    fences = build_fences(col_props)
    rocks_m, rocks_p = build_rocks(col_props)
    tsubo, tsubo_w = build_tsubo(col_props)
    petals = build_ground_petals(col_props)
    print("props ok")
    build_lighting()
    scene_settings()
    # stats
    deps = bpy.context.evaluated_depsgraph_get()
    nverts = 0
    nfaces = 0
    nobjs = 0
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            me = ob.evaluated_get(deps).data
            nverts += len(me.vertices)
            nfaces += len(me.polygons)
            nobjs += 1
    print(f"STATS objects={nobjs} verts={nverts} faces={nfaces} "
          f"time={time.time()-t0:.1f}s")
    # tidy collection organization
    assign = {
        "Terrain": col_terrain, "GravelZen": col_terrain, "PathStones": col_terrain,
        "Pagoda": col_pagoda,
        "Sakura": col_veg, "Maple": col_veg, "Pine": col_veg, "Bamboo": col_veg,
        "Ferns": col_veg, "Grass": col_veg, "Distant": col_veg,
        "PondWater": col_pond, "Waterfall": col_pond, "Foam": col_pond,
        "Lily": col_pond, "Koi": col_pond, "Bridge": col_pond,
        "Lantern": col_props, "Flame": col_props, "Torii": col_props,
        "Fences": col_props, "Rocks": col_props, "Tsubo": col_props,
        "GroundPetals": col_props,
    }
    for ob in list(bpy.data.objects):
        for pref, target in assign.items():
            if ob.name.startswith(pref):
                if target not in ob.users_collection:
                    for c in list(ob.users_collection):
                        c.objects.unlink(ob)
                    target.objects.link(ob)
                break
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print("saved", BLEND_PATH)

if __name__ == "__main__":
    main()
