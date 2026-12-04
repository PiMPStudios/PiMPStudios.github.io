"""Geometry core for the pagoda garden generator.

Everything is built through the `Comp` (compound) class: parametric primitives
and surfaces are appended into per-material buckets, then emitted as a single
mesh per compound.  This keeps object/draw-call counts low while allowing very
detailed construction, and it never depends on Blender's contextual operators
(which makes background execution reliable).
"""
import math
import random as _random

import numpy as np
import bpy
import bmesh
from mathutils import Matrix, Vector, Euler

# ---------------------------------------------------------------------------
# global state helpers
# ---------------------------------------------------------------------------

R = _random.Random(20261130)          # shared deterministic RNG
_WARN = []


def seed(n):
    global R
    R = _random.Random(n)


def warn(msg):
    _WARN.append(msg)


def stats():
    return list(_WARN)


def coll(name, parent=None):
    """Get/create a collection (nested under `parent` collection name if given)."""
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        p = bpy.data.collections.get(parent) if parent else bpy.context.scene.collection
        if p is None:
            p = bpy.context.scene.collection
        p.children.link(c)
    return c


def link_only(obj, c):
    for uc in obj.users_collection:
        if uc != c:
            uc.objects.unlink(obj)
    if obj.name not in c.objects:
        c.objects.link(obj)


# ---------------------------------------------------------------------------
# small math helpers
# ---------------------------------------------------------------------------

def V(x, y=0.0, z=0.0):
    """Vector from (x,y,z), a 2/3-sequence, or another Vector."""
    if isinstance(x, Vector):
        return x.copy()
    if isinstance(x, (tuple, list)) or hasattr(x, "__getitem__") and not isinstance(x, (int, float, str)):
        try:
            seq = tuple(x)
        except TypeError:
            return Vector((float(x), float(y), float(z)))
        if len(seq) == 2:
            return Vector((float(seq[0]), float(seq[1]), float(y)))
        return Vector((float(seq[0]), float(seq[1]), float(seq[2])))
    return Vector((float(x), float(y), float(z)))


def M(loc=None, rot=None, scale=None):
    """Translation/rotation/scale matrix (rot = euler XYZ radians)."""
    m = Matrix.Identity(4)
    if scale is not None:
        try:
            s = tuple(scale)
        except TypeError:
            s = (scale, scale, scale)
        if len(s) == 2:
            s = (s[0], s[1], 1.0)
        m.scale(Vector(s))
    if rot is not None:
        try:
            r = tuple(rot)
        except TypeError:
            r = (rot, rot, rot)
        if len(r) == 2:
            r = (r[0], r[1], 0.0)
        m = (Matrix.Rotation(r[2], 4, 'Z') @ Matrix.Rotation(r[1], 4, 'Y') @
             Matrix.Rotation(r[0], 4, 'X') @ m)
    if loc is not None:
        m.translation += V(loc)
    return m


def rot_between(a, b):
    """Rotation matrix taking direction a onto b (shortest arc)."""
    a = Vector(a).normalized()
    b = Vector(b).normalized()
    try:
        return a.rotation_difference(b).to_matrix().to_4x4()
    except Exception:
        return Matrix.Identity(4)


def align_z(direction, roll=0.0):
    """Matrix rotating local +Z onto `direction`, with roll about that axis."""
    d = Vector(direction)
    if d.length < 1e-9:
        return Matrix.Identity(4)
    d = d.normalized()
    up = V(0, 0, 1)
    if abs(d.dot(up)) > 0.9999:
        m = Matrix.Identity(4)
    else:
        m = up.rotation_difference(d).to_matrix().to_4x4()
    if roll:
        m = m @ Matrix.Rotation(roll, 4, 'Z')
    return m


def frame(tangent, up=None):
    """Orthonormal frame (x, y, z=tangent) with y as close to `up` as possible."""
    t = Vector(tangent).normalized()
    u = Vector(up if up is not None else (0, 0, 1))
    if abs(t.dot(u)) > 0.999:
        u = V(1, 0, 0) if abs(t.x) < 0.9 else V(0, 1, 0)
    x = u.cross(t).normalized()
    y = t.cross(x).normalized()
    return x, y, t


def lerp(a, b, t):
    return a + (b - a) * t


def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def clamp(v, a, b):
    return a if v < a else (b if v > b else v)


def smoothstep(e0, e1, x):
    if e1 == e0:
        return 0.0 if x < e0 else 1.0
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def catmull(pts, n=16, closed=False):
    """Dense polyline through control points (Centripetal-ish Catmull-Rom)."""
    pts = [Vector(p) for p in pts]
    if len(pts) < 2:
        return pts
    P = ([pts[-1]] + pts + [pts[0]]) if closed else ([pts[0]] + pts + [pts[-1]])
    out = []
    seg = len(pts) if closed else len(pts) - 1
    for i in range(seg):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for j in range(n):
            t = j / float(n)
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t +
                              (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1] if not closed else out[0])
    return out


def gauss(x, mu=0.5, sig=0.25):
    return math.exp(-((x - mu) ** 2) / (2 * sig * sig))


# ---------------------------------------------------------------------------
# Geo: one material's worth of raw geometry
# ---------------------------------------------------------------------------

class Geo:
    __slots__ = ('v', 'f', 'uv')

    def __init__(self):
        self.v = []
        self.f = []
        self.uv = []

    def __len__(self):
        return len(self.v)

    @property
    def empty(self):
        return not self.f

    def add_face(self, pts, uvs=None):
        i0 = len(self.v)
        self.v.extend(pts)
        if uvs is None:
            self.uv.extend([(0.0, 0.0)] * len(pts))
        else:
            self.uv.extend(uvs)
        self.f.append(tuple(range(i0, i0 + len(pts))))
        return self.f[-1]

    def strip(self, rows, uvs=None, closed=False):
        """rows: list of lists of (x,y,z). Builds quads between consecutive rows."""
        nuv = None
        if uvs is not None:
            nuv = uvs
        nr = len(rows)
        for r in range(nr - 1):
            a, b = rows[r], rows[r + 1]
            n = min(len(a), len(b))
            for i in range(n - 1):
                u0 = nuv[r][i] if nuv else None
                u1 = nuv[r][i + 1] if nuv else None
                u2 = nuv[r + 1][i + 1] if nuv else None
                u3 = nuv[r + 1][i] if nuv else None
                self.add_face([a[i], b[i], b[i + 1], a[i + 1]],
                              [u0, u1, u2, u3] if nuv else None)
        if closed:
            a, b = rows[-1], rows[0]
            n = min(len(a), len(b))
            for i in range(n - 1):
                self.add_face([a[i], b[i], b[i + 1], a[i + 1]])

    def xform(self, m):
        if m is None:
            return self
        mm = m
        for i, p in enumerate(self.v):
            self.v[i] = mm @ Vector(p)
        return self

    def translate(self, t):
        t = Vector(t)
        for i, p in enumerate(self.v):
            self.v[i] = (p[0] + t.x, p[1] + t.y, p[2] + t.z)
        return self

    def split_per_face(self):
        """Duplicate verts so every face owns its own (needed for hard edges/UVs)."""
        nv, nf, nuv = [], [], []
        for face in self.f:
            base = len(nv)
            for k, vi in enumerate(face):
                nv.append(self.v[vi])
                nuv.append(self.uv[vi] if k < len(self.uv) else (0, 0))
            nf.append(tuple(range(base, base + len(face))))
        self.v, self.f, self.uv = nv, nf, nuv
        return self

    def uv_triplanar(self, scale=1.0, offset=(0.0, 0.0, 0.0)):
        """Per-face planar projection along the dominant normal axis (no seams in
        texture space, small discontinuities hidden by noise textures)."""
        self.split_per_face()
        ox, oy, oz = offset
        for fi, face in enumerate(self.f):
            # face normal
            p0 = Vector(self.v[face[0]])
            p1 = Vector(self.v[face[1]])
            p2 = Vector(self.v[face[2]])
            n = (p1 - p0).cross(p2 - p0)
            if n.length < 1e-12:
                n = V(0, 0, 1)
            n.normalize()
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for vi in face:
                p = self.v[vi]
                if az >= ax and az >= ay:
                    u, v = p.x + ox, p.y + oy
                elif ax >= ay:
                    u, v = p.y + oy, p.z + oz
                else:
                    u, v = p.x + ox, p.z + oz
            # assign (loop again to keep deterministic order)
                self.uv[vi] = ((u) * scale, (v) * scale)
        return self

    def uv_planar(self, axis='Z', scale=1.0, offset=(0.0, 0.0)):
        for vi, p in enumerate(self.v):
            if axis == 'Z':
                self.uv[vi] = ((p[0] + offset[0]) * scale, (p[1] + offset[1]) * scale)
            elif axis == 'X':
                self.uv[vi] = ((p[1] + offset[0]) * scale, (p[2] + offset[1]) * scale)
            else:
                self.uv[vi] = ((p[0] + offset[0]) * scale, (p[2] + offset[1]) * scale)
        return self

    def bounds(self):
        if not self.v:
            return None
        xs = [p[0] for p in self.v]
        ys = [p[1] for p in self.v]
        zs = [p[2] for p in self.v]
        return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))

    def weld(self, eps=1e-5):
        """Weld coincident verts (first-seen UV wins)."""
        key = {}
        remap = []
        nv, nuv = [], []
        for i, p in enumerate(self.v):
            k = (round(p[0] / eps), round(p[1] / eps), round(p[2] / eps))
            j = key.get(k)
            if j is None:
                j = len(nv)
                key[k] = j
                nv.append(p)
                nuv.append(self.uv[i] if i < len(self.uv) else (0.0, 0.0))
            remap.append(j)
        nf = []
        for f in self.f:
            nf.append(tuple(dict.fromkeys(remap[i] for i in f)))
        self.v, self.uv, self.f = nv, nuv, [f for f in nf if len(f) >= 3]
        return self


# ---------------------------------------------------------------------------
# Comp: multi-material compound builder
# ---------------------------------------------------------------------------

class Comp:
    def __init__(self, name="comp"):
        self.name = name
        self.geos = {}

    # -- infrastructure ----------------------------------------------------
    def g(self, mat):
        return self.geos.setdefault(mat, Geo())

    def has(self, mat):
        return mat in self.geos and self.geos[mat].f

    def nverts(self):
        return sum(len(g.v) for g in self.geos.values())

    def nfaces(self):
        return sum(len(g.f) for g in self.geos.values())

    def deform(self, mat, start_index, fn):
        """Apply fn((x,y,z)) -> (x,y,z) to geometry added after `start_index`."""
        gg = self.g(mat)
        for i in range(start_index, len(gg.v)):
            gg.v[i] = Vector(fn(gg.v[i]))
        return self

    def mark(self, mat):
        return len(self.g(mat).v)

    def bounds(self):
        b = None
        for g in self.geos.values():
            gb = g.bounds()
            if not gb:
                continue
            if b is None:
                b = list(gb)
            else:
                b = [min(b[0], gb[0]), min(b[1], gb[1]), min(b[2], gb[2]),
                     max(b[3], gb[3]), max(b[4], gb[4]), max(b[5], gb[5])]
        return b

    def xform(self, m):
        for g in self.geos.values():
            g.xform(m)
        return self

    def merge(self, other, m=None):
        """Merge another comp into this one (optionally transformed)."""
        for mat, gg in other.geos.items():
            dst = self.g(mat)
            off = len(dst.v)
            if m is not None:
                dst.v.extend([m @ Vector(p) for p in gg.v])
            else:
                dst.v.extend(gg.v)
            dst.uv.extend(gg.uv)
            dst.f.extend(tuple(off + i for i in f) for f in gg.f)
        return self

    def add_geo(self, mat, verts, faces, uvs=None, m=None):
        dst = self.g(mat)
        off = len(dst.v)
        if m is not None:
            dst.v.extend([m @ Vector(p) for p in verts])
        else:
            dst.v.extend([tuple(p) for p in verts])
        dst.uv.extend(uvs if uvs is not None else [(0.0, 0.0)] * len(verts))
        dst.f.extend(tuple(off + i for i in f) for f in faces)
        return self

    # -- primitive: arbitrary polygon -------------------------------------
    def poly(self, mat, pts, uvs=None, flip=False, double=False):
        p = list(pts)
        if flip:
            p = p[::-1]
            if uvs:
                uvs = uvs[::-1]
        if double:
            self.g(mat).add_face(p, uvs)
            self.g(mat).add_face(p[::-1], uvs[::-1] if uvs else None)
        else:
            self.g(mat).add_face(p, uvs)
        return self

    # -- primitive: box / rounded box --------------------------------------
    def box(self, mat, center, size, rot=None, bevel=0.0, bseg=1, uv_scale=1.0,
            uv_offset=(0.0, 0.0), taper=None):
        """Box (optionally rounded). `size` = full extents (sx, sy, sz)."""
        c = Vector(center)
        sx, sy, sz = size
        if bevel and bevel > 1e-6:
            sub = min(sx, sy, sz) * 0.49
            r = min(bevel, sub)
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            # scale to unit then bevel in normalised space
            sc = Vector((sx, sy, sz))
            bmesh.ops.scale(bm, verts=bm.verts, vec=(sx, sy, sz))
            seg = max(1, int(bseg))
            rr = min(r / min(sx, sy, sz), 0.49) * min(sx, sy, sz)
            try:
                bmesh.ops.bevel(bm, geom=list(bm.edges), offset=rr, segments=seg,
                                profile=0.5, affect='EDGES', clamp_overlap=True)
            except Exception:
                pass
            if taper is not None:
                for v in bm.verts:
                    t = lerp(1.0, taper, (v.co.z / sz) + 0.5)
                    v.co.x *= t
                    v.co.y *= t
            me = bpy.data.meshes.new("tmp")
            bm.to_mesh(me)
            bm.free()
            verts = [tuple(v.co) for v in me.vertices]
            faces = [tuple(p.vertices) for p in me.polygons]
            uvs = None
            objmat = M(loc=c, rot=rot)
            self.add_geo(mat, verts, faces, None, objmat)
            # triplanar UVs on the newly added geometry only
            self._retarget_triplanar(mat, objmat, uv_scale, uv_offset)
            bpy.data.meshes.remove(me)
            return self
        # plain box: 6 faces, own verts each
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        faces_local = [
            [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
            [(-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz)],
            [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
            [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)],
            [(-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)],
            [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
        ]
        if taper is not None:
            faces_local = [[(p[0] * lerp(1.0, taper, (p[2] / sz) + 0.5),
                             p[1] * lerp(1.0, taper, (p[2] / sz) + 0.5), p[2]) for p in f]
                           for f in faces_local]
        m = M(loc=c, rot=rot)
        gg = self.g(mat)
        off = len(gg.v)
        for f in faces_local:
            gg.v.extend([m @ Vector(p) for p in f])
        gg.uv.extend([(0, 0)] * len(faces_local) * 4)
        for i in range(len(faces_local)):
            gg.f.append(tuple(off + i * 4 + k for k in range(4)))
        self._retarget_triplanar(mat, None, uv_scale, uv_offset,
                                 from_index=off)
        return self

    def _retarget_triplanar(self, mat, m, uv_scale, uv_offset, from_index=0):
        gg = self.g(mat)
        ox, oy = uv_offset
        for face in gg.f:
            if face[0] < from_index:
                continue
            p0 = Vector(gg.v[face[0]])
            p1 = Vector(gg.v[face[1]])
            p2 = Vector(gg.v[face[2]])
            n = (p1 - p0).cross(p2 - p0)
            if n.length < 1e-12:
                n = V(0, 0, 1)
            n.normalize()
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for vi in face:
                p = gg.v[vi]
                if az >= ax and az >= ay:
                    u, v = p.x, p.y
                elif ax >= ay:
                    u, v = p.y, p.z
                else:
                    u, v = p.x, p.z
                gg.uv[vi] = ((u + ox) * uv_scale, (v + oy) * uv_scale)

    def beam(self, mat, p0, p1, w, h=None, roll=0.0, bevel=0.0, bseg=1,
             uv_scale=1.0, up=None, taper=None):
        """Rectangular beam from p0 to p1 (local Z along the run)."""
        h = w if h is None else h
        return self.box_run(mat, p0, p1, w, h, bevel=bevel, bseg=bseg,
                            uv_scale=uv_scale, roll=roll)

    def box_xform(self, mat, center, size, matrix, bevel=0.0, bseg=1,
                  uv_scale=1.0, uv_offset=(0.0, 0.0)):
        """Box placed through an arbitrary matrix."""
        sx, sy, sz = size
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        if bevel and bevel > 1e-6:
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, verts=bm.verts, vec=(sx, sy, sz))
            rr = min(bevel, min(sx, sy, sz) * 0.45)
            try:
                bmesh.ops.bevel(bm, geom=list(bm.edges), offset=rr,
                                segments=max(1, int(bseg)), profile=0.5,
                                affect='EDGES', clamp_overlap=True)
            except Exception:
                pass
            me = bpy.data.meshes.new("tmp")
            bm.to_mesh(me)
            bm.free()
            verts = [tuple(v.co) for v in me.vertices]
            faces = [tuple(p.vertices) for p in me.polygons]
            bpy.data.meshes.remove(me)
            self.add_geo(mat, verts, faces, None, matrix)
            self._retarget_triplanar(mat, None, uv_scale, uv_offset)
            return self
        faces_local = [
            [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
            [(-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz)],
            [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
            [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)],
            [(-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz)],
            [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
        ]
        gg = self.g(mat)
        off = len(gg.v)
        for f in faces_local:
            gg.v.extend([matrix @ Vector(p) for p in f])
        gg.uv.extend([(0, 0)] * 24)
        for i in range(6):
            gg.f.append(tuple(off + i * 4 + k for k in range(4)))
        self._retarget_triplanar(mat, None, uv_scale, uv_offset, from_index=off)
        return self

    def box_run(self, mat, p0, p1, w, h, bevel=0.0, bseg=1, uv_scale=1.0, roll=0.0):
        """Beam along p0->p1: `w` stays horizontal, `h` stays vertical."""
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        L = d.length
        if L < 1e-7:
            return self
        x, y, z = frame(d, up=V(0, 0, 1))
        if roll:
            c, s = math.cos(roll), math.sin(roll)
            x, y = x * c + y * s, -x * s + y * c
        mm = Matrix(((x[0], y[0], z[0], 0.0),
                     (x[1], y[1], z[1], 0.0),
                     (x[2], y[2], z[2], 0.0),
                     (0.0, 0.0, 0.0, 1.0)))
        mid = (p0 + p1) * 0.5
        mm = Matrix.Translation(mid) @ mm
        return self.box_xform(mat, (0, 0, 0), (w, h, L), mm, bevel=bevel,
                              bseg=bseg, uv_scale=uv_scale)

    # -- primitive: cylinder / cone ---------------------------------------
    def cyl(self, mat, p0, p1, r0, r1=None, seg=16, caps=True, uv_scale=1.0,
            bulge=0.0, u_repeat=1.0):
        """Tapered cylinder; p0 bottom, p1 top; r0/r1 radii (bulge mid swelling)."""
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        L = d.length
        if L < 1e-7:
            return self
        r1 = r0 if r1 is None else r1
        m = Matrix.Translation(p0) @ align_z(d)
        seg = max(3, int(seg))
        rows = 2 if abs(bulge) < 1e-6 else 6
        gg = self.g(mat)
        ring = []
        for j in range(rows + 1):
            t = j / float(rows)
            r = lerp(r0, r1, t)
            if bulge:
                r += bulge * math.sin(math.pi * t)
            row = []
            for i in range(seg):
                a = 2.0 * math.pi * i / seg
                row.append(m @ V(math.cos(a) * r, math.sin(a) * r, L * t))
            ring.append(row)
        uvs = [[(i / seg * r0 * 2 * math.pi * uv_scale * u_repeat,
                 L * t * uv_scale) for i in range(seg)] for t in
               (j / float(rows) for j in range(rows + 1))]
        gg.strip(ring, uvs, closed=True)
        if caps:
            for (t, r, flip) in ((0.0, r0, True), (1.0, r1, False)):
                rr = r + (bulge * math.sin(math.pi * t) if bulge else 0.0)
                ctr = m @ V(0, 0, L * t)
                for i in range(seg):
                    a0 = 2.0 * math.pi * i / seg
                    a1 = 2.0 * math.pi * (i + 1) / seg
                    p0_ = m @ V(math.cos(a0) * rr, math.sin(a0) * rr, L * t)
                    p1_ = m @ V(math.cos(a1) * rr, math.sin(a1) * rr, L * t)
                    if flip:
                        gg.add_face([ctr, p1_, p0_])
                    else:
                        gg.add_face([ctr, p0_, p1_])
        return self

    def cyl_bend(self, mat, path, r0, r1=None, seg=12, caps=True, uv_scale=1.0,
                 radii=None, twist=0.0):
        """Cylinder swept along a polyline path with parallel-transport frames."""
        path = [Vector(p) for p in path]
        if len(path) < 2:
            return self
        r1 = r0 if r1 is None else r1
        seg = max(3, int(seg))
        xs, ys, zs = [V(1, 0, 0)], [V(0, 1, 0)], []
        frames = []
        prev = None
        for i in range(len(path)):
            if i == 0:
                t = (path[1] - path[0]).normalized()
            elif i == len(path) - 1:
                t = (path[-1] - path[-2]).normalized()
            else:
                t = ((path[i + 1] - path[i]).normalized() +
                     (path[i] - path[i - 1]).normalized())
                if t.length < 1e-6:
                    t = (path[i + 1] - path[i]).normalized()
                t = t.normalized()
            x, y, tz = frame(t, up=prev if prev is not None else V(0, 0, 1))
            prev = y
            frames.append((x, y, tz))
        gg = self.g(mat)
        arc = 0.0
        ring, uvs = [], []
        for i, p in enumerate(path):
            tt = i / float(len(path) - 1)
            if radii is not None:
                r = _sample_curve(radii, tt)
            else:
                r = lerp(r0, r1, tt)
            x, y, _ = frames[i]
            tw = twist * tt
            row = []
            u = arc * uv_scale
            for k in range(seg):
                a = 2.0 * math.pi * k / seg + tw
                row.append(p + x * (math.cos(a) * r) + y * (math.sin(a) * r))
            ring.append(row)
            uvs.append([(k / seg * 2 * math.pi * max(r, 0.01) * uv_scale, u)
                        for k in range(seg)])
            if i > 0:
                arc += (path[i] - path[i - 1]).length
        gg.strip(ring, uvs, closed=True)
        if caps:
            for idx, flip in ((0, True), (-1, False)):
                x, y, _ = frames[idx]
                r = _sample_curve(radii, 0.0 if idx == 0 else 1.0) if radii else (r0 if idx == 0 else r1)
                for k in range(seg):
                    a0 = 2.0 * math.pi * k / seg
                    a1 = 2.0 * math.pi * (k + 1) / seg
                    q0 = path[idx] + x * math.cos(a0) * r + y * math.sin(a0) * r
                    q1 = path[idx] + x * math.cos(a1) * r + y * math.sin(a1) * r
                    if flip:
                        gg.add_face([path[idx], q1, q0])
                    else:
                        gg.add_face([path[idx], q0, q1])
        return self

    # -- primitive: sphere / ellipsoid ------------------------------------
    def sphere(self, mat, center, radius, seg=16, ring=10, uv_scale=1.0,
               squash=None, matrix=None):
        c = Vector(center)
        seg, ring = max(4, int(seg)), max(3, int(ring))
        sq = squash or (1, 1, 1)
        base = matrix if matrix is not None else Matrix.Identity(4)
        rows, uvs = [], []
        for j in range(ring + 1):
            v = j / float(ring)
            phi = math.pi * v
            z = math.cos(phi)
            r = math.sin(phi)
            row = []
            for i in range(seg):
                u = i / float(seg)
                th = 2.0 * math.pi * u
                p = V(math.cos(th) * r * sq[0], math.sin(th) * r * sq[1], z * sq[2])
                row.append(base @ (c + Vector((p.x * radius, p.y * radius, p.z * radius))))
            rows.append(row)
            uvs.append([(i / seg * 2 * math.pi * radius * uv_scale,
                         v * 2 * radius * uv_scale) for i in range(seg)])
        gg = self.g(mat)
        # pole caps as triangle fans converted to tiny quads: use strip + fans
        for r in range(ring):
            a, b = rows[r], rows[r + 1]
            for i in range(seg):
                i2 = (i + 1) % seg
                if r == 0:
                    gg.add_face([a[i], b[i2], b[i]], [uvs[r][i], uvs[r + 1][i2], uvs[r + 1][i]])
                elif r == ring - 1:
                    gg.add_face([a[i], a[i2], b[i]], [uvs[r][i], uvs[r][i2], uvs[r + 1][i]])
                else:
                    gg.add_face([a[i], b[i], b[i2], a[i2]],
                                [uvs[r][i], uvs[r + 1][i], uvs[r + 1][i2], uvs[r][i2]])
        return self

    def ellipsoid_deform(self, mat, center, radius, fn, seg=24, ring=14, uv_scale=1.0):
        """Sphere whose radius is modulated by fn(u,v) -> scale multiplier."""
        c = Vector(center)
        rows, uvs = [], []
        for j in range(ring + 1):
            v = j / float(ring)
            phi = math.pi * v
            row = []
            for i in range(seg):
                u = i / float(seg)
                th = 2.0 * math.pi * u
                rr = radius * fn(u, v, th, phi)
                row.append(c + V(math.cos(th) * math.sin(phi) * rr,
                                 math.sin(th) * math.sin(phi) * rr,
                                 math.cos(phi) * rr))
            rows.append(row)
            uvs.append([(u * 2 * radius * uv_scale, v * 2 * radius * uv_scale)
                        for u in (i / float(seg) for i in range(seg))])
        gg = self.g(mat)
        for r in range(ring):
            a, b = rows[r], rows[r + 1]
            for i in range(seg):
                i2 = (i + 1) % seg
                if r == 0:
                    gg.add_face([a[i], b[i2], b[i]])
                elif r == ring - 1:
                    gg.add_face([a[i], a[i2], b[i]])
                else:
                    gg.add_face([a[i], b[i], b[i2], a[i2]])
        return self

    # -- primitive: disc / ring -------------------------------------------
    def disc(self, mat, center, r0, r1, n=32, normal=(0, 0, 1), uv_scale=1.0,
             flip=False):
        """Annulus (r0 may be 0 for a full disc). Double-sided not implied."""
        c = Vector(center)
        m = rot_between(V(0, 0, 1), Vector(normal))
        n = max(3, int(n))
        gg = self.g(mat)
        for i in range(n):
            a0 = 2.0 * math.pi * i / n
            a1 = 2.0 * math.pi * (i + 1) / n
            if r0 <= 1e-7:
                p0 = c + m @ V(math.cos(a0) * r1, math.sin(a0) * r1, 0)
                p1 = c + m @ V(math.cos(a1) * r1, math.sin(a1) * r1, 0)
                tri = [c, p1, p0] if flip else [c, p0, p1]
                gg.add_face(tri)
            else:
                q0 = c + m @ V(math.cos(a0) * r0, math.sin(a0) * r0, 0)
                q1 = c + m @ V(math.cos(a1) * r0, math.sin(a1) * r0, 0)
                p0 = c + m @ V(math.cos(a0) * r1, math.sin(a1) * r1, 0)
                p1 = c + m @ V(math.cos(a1) * r1, math.sin(a1) * r1, 0)
                quad = [p0, p1, q1, q0] if flip else [q0, q1, p1, p0]
                gg.add_face(quad)
        return self

    def torus(self, mat, center, R, r, n=28, m=10, axis='Z', uv_scale=1.0,
              squash=1.0):
        c = Vector(center)
        rows = []
        um = Matrix.Identity(4)
        if axis == 'X':
            um = Matrix.Rotation(math.pi / 2, 4, 'Y')
        elif axis == 'Y':
            um = Matrix.Rotation(-math.pi / 2, 4, 'X')
        for j in range(m):
            b = 2.0 * math.pi * j / m
            row = []
            for i in range(n):
                a = 2.0 * math.pi * i / n
                rr = R + r * math.cos(b)
                p = V(math.cos(a) * rr, math.sin(a) * rr, r * math.sin(b) * squash)
                row.append(c + um @ p)
            rows.append(row)
        self.g(mat).strip(rows, closed=True)
        return self

    # -- primitive: surface of revolution ---------------------------------
    def revolve(self, mat, profile, cx=0.0, cy=0.0, center=(0, 0, 0), seg=24,
                uv_scale=1.0, closed=False, rot=0.0, radius_fn=None, matrix=None):
        """profile: list of (radius, z). Axis is local Z, placed at `center`."""
        prof = [(float(r), float(z)) for r, z in profile]
        seg = max(3, int(seg))
        base = matrix if matrix is not None else M(loc=center, rot=(0, 0, rot))
        rows, uvs = [], []
        arc = 0.0
        for k, (r, z) in enumerate(prof):
            row = []
            for i in range(seg):
                a = 2.0 * math.pi * i / seg
                rr = r if radius_fn is None else radius_fn(a, r, z)
                row.append(base @ V(cx + math.cos(a) * rr, cy + math.sin(a) * rr, z))
            rows.append(row)
            if k > 0:
                pr, pz = prof[k - 1]
                arc += math.hypot(r - pr, z - pz)
            uvs.append([(i / seg * 2 * math.pi * max(r, 1e-4) * uv_scale,
                         arc * uv_scale) for i in range(seg)])
        self.g(mat).strip(rows, uvs, closed=True)
        if not closed and prof[0][0] > 1e-7:
            self._cap_rows(mat, rows[0], flip=True)
        if not closed and prof[-1][0] > 1e-7:
            self._cap_rows(mat, rows[-1], flip=False)
        return self

    def _cap_rows(self, mat, row, flip=False):
        gg = self.g(mat)
        ctr = Vector((0, 0, 0))
        for p in row:
            ctr += p
        ctr /= len(row)
        n = len(row)
        for i in range(n):
            a, b = row[i], row[(i + 1) % n]
            if flip:
                gg.add_face([ctr, b, a])
            else:
                gg.add_face([ctr, a, b])

    # -- primitive: parametric surface ------------------------------------
    def surface(self, mat, fn, nu, nv, closed_u=False, closed_v=False,
                uv_fn=None, flip=False):
        """fn(u,v) -> (x,y,z) or (x,y,z,u,v)."""
        rows, uvs = [], []
        for j in range(nv + 1):
            v = j / float(nv)
            row = []
            uvrow = []
            uu = nu + 1 if closed_u else nu
            for i in range(uu):
                u = i / float(nu) if not closed_u else i / float(nu)
                res = fn(u, v)
                if len(res) == 5:
                    x, y, z, tu, tv = res
                else:
                    x, y, z = res[0], res[1], res[2]
                    tu, tv = (u, v) if uv_fn is None else uv_fn(u, v)
                row.append(V(x, y, z))
                uvrow.append((tu, tv))
            rows.append(row)
            uvs.append(uvrow)
        gg = self.g(mat)
        for r in range(nv):
            a, b = rows[r], rows[r + 1]
            ua, ub = uvs[r], uvs[r + 1]
            n = len(a) - 1
            for i in range(n):
                quad = [a[i], b[i], b[i + 1], a[i + 1]]
                quv = [ua[i], ub[i], ub[i + 1], ua[i + 1]]
                if flip:
                    quad = quad[::-1]
                    quv = quv[::-1]
                gg.add_face(quad, quv)
        if closed_v:
            a, b = rows[-1], rows[0]
            ua, ub = uvs[-1], uvs[0]
            for i in range(len(a) - 1):
                gg.add_face([a[i], b[i], b[i + 1], a[i + 1]],
                            [ua[i], ub[i], ub[i + 1], ua[i + 1]])
        return self

    # -- primitive: swept profile (tube with arbitrary section) ------------
    def sweep(self, mat, path, profile, closed=True, uv_scale=1.0,
              scale_fn=None, roll_fn=None, cap=False, up=None):
        """Sweep a 2D profile along a 3D path using parallel transport frames.

        profile: list of (px, py) in section space; path: list of Vector-ish.
        """
        path = [Vector(p) for p in path]
        if len(path) < 2:
            return self
        prof = [(float(a), float(b)) for a, b in profile]
        frames = []
        prev_up = None
        for i in range(len(path)):
            if i == 0:
                t = (path[1] - path[0]).normalized()
            elif i == len(path) - 1:
                t = (path[-1] - path[-2]).normalized()
            else:
                t = ((path[i + 1] - path[i]).normalized() +
                     (path[i] - path[i - 1]).normalized())
                if t.length < 1e-6:
                    t = path[i + 1] - path[i]
                t = t.normalized()
            hint = up if up is not None else (prev_up if prev_up is not None else V(0, 0, 1))
            x, y, _ = frame(t, up=hint)
            prev_up = y
            frames.append((x, y))
        gg = self.g(mat)
        # section perimeter coords (for u)
        su = [0.0]
        for k in range(1, len(prof)):
            su.append(su[-1] + math.hypot(prof[k][0] - prof[k - 1][0],
                                          prof[k][1] - prof[k - 1][1]))
        if closed:
            su.append(su[-1] + math.hypot(prof[0][0] - prof[-1][0],
                                          prof[0][1] - prof[-1][1]))
        arc = 0.0
        rows, uvs = [], []
        for i, p in enumerate(path):
            x, y = frames[i]
            s = 1.0 if scale_fn is None else scale_fn(i / float(len(path) - 1))
            roll = 0.0 if roll_fn is None else roll_fn(i / float(len(path) - 1))
            cr, sr = math.cos(roll), math.sin(roll)
            row = []
            for (px, py) in prof:
                qx = (px * cr - py * sr) * s
                qy = (px * sr + py * cr) * s
                row.append(p + x * qx + y * qy)
            rows.append(row)
            uvs.append([(su[k] * s * uv_scale, arc * uv_scale)
                        for k in range(len(prof))])
            if i > 0:
                arc += (path[i] - path[i - 1]).length
        for r in range(len(path) - 1):
            a, b = rows[r], rows[r + 1]
            ua, ub = uvs[r], uvs[r + 1]
            n = len(prof)
            rng = range(n) if closed else range(n - 1)
            for i in rng:
                j = (i + 1) % n if closed else i + 1
                gg.add_face([a[i], b[i], b[j], a[j]],
                            [((ua[i][0]), ua[i][1]), ((ub[i][0]), ub[i][1]),
                             ((ub[j][0]), ub[j][1]), ((ua[j][0]), ua[j][1])])
        if cap and not closed:
            self._cap_rows(mat, rows[0], flip=True)
            self._cap_rows(mat, rows[-1], flip=False)
        return self

    # -- primitive: card (billboard-ish quad for foliage) ------------------
    def card(self, mat, origin, size, rot=(0, 0, 0), up=(0, 0, 1), lean=0.0,
             uv_rect=(0, 0, 1, 1), bend=0.0, double=False, matrix=None,
             height=None, segments=2):
        """Foliage card: quad (optionally bent, optionally multi-segment).

        Faces are single-sided geometry; the alpha materials disable backface
        culling, so they read from both directions without duplicate quads.
        """
        w = size
        h = height if height is not None else size
        m = matrix if matrix is not None else M(loc=origin, rot=rot)
        gg = self.g(mat)
        for s in range(segments):
            z0 = h * s / segments
            z1 = h * (s + 1) / segments
            r0 = 1.0 - (s / segments)
            w0 = w * (1.0 - 0.35 * (s / segments))
            w1 = w * (1.0 - 0.35 * ((s + 1) / segments))
            # bend backwards along +Y local
            b0 = bend * z0 * z0 / max(h, 1e-6)
            b1 = bend * z1 * z1 / max(h, 1e-6)
            p0 = m @ V(-w0 * 0.5, b0, z0)
            p1 = m @ V(w0 * 0.5, b0, z0)
            p2 = m @ V(w1 * 0.5, b1, z1)
            p3 = m @ V(-w1 * 0.5, b1, z1)
            u0, v0, u1, v1 = uv_rect
            vv0 = v0 + (v1 - v0) * s / segments
            vv1 = v0 + (v1 - v0) * (s + 1) / segments
            gg.add_face([p0, p1, p2, p3], [(u0, vv0), (u1, vv0), (u1, vv1), (u0, vv1)])
            if double:
                gg.add_face([p3, p2, p1, p0], [(u0, vv1), (u1, vv1), (u1, vv0), (u0, vv0)])
        return self

    def card_cross(self, mat, origin, size, height=None, rot=(0, 0, 0),
                   uv_rect=(0, 0, 1, 1), n=2, bend=0.0, jitter=0.0):
        for i in range(n):
            a = rot[2] + math.pi * i / n + (R.uniform(-jitter, jitter) if jitter else 0.0)
            self.card(mat, origin, size, rot=(rot[0], rot[1], a), height=height,
                      uv_rect=uv_rect, bend=bend)
        return self

    # -- emission / misc ---------------------------------------------------
    def emit(self, mat, verts, faces):
        self.add_geo(mat, verts, faces)
        return self

    # -- output ------------------------------------------------------------
    def to_mesh(self, name, materials, coll_name=None, recalc=True, uv_fill=True,
                parent_scale=None):
        """Build a Blender mesh object. `materials` gives slot order."""
        used = [m for m in materials if self.has(m)]
        for m in sorted(self.geos):
            if m not in used and self.has(m):
                used.append(m)
        if not used:
            return None
        Vv, Ff, Uv, Midx = [], [], [], []
        me = bpy.data.meshes.new(name)
        for mi, mname in enumerate(used):
            gg = self.geos[mname]
            off = len(Vv)
            Vv.extend(gg.v)
            Uv.extend(gg.uv)
            for f in gg.f:
                Ff.append(tuple(off + i for i in f))
                Midx.append(mi)
            me.materials.append(_mat(mname))
        if not Ff:
            bpy.data.meshes.remove(me)
            return None
        ok = self._fast_fill(me, Vv, Ff, Uv, Midx)
        if not ok:
            me.from_pydata([tuple(v) for v in Vv], [], Ff)
            uv = me.uv_layers.new(name="UVMap")
            for p in me.polygons:
                for loop in p.loop_indices:
                    uv.data[loop].uv = Uv[me.loops[loop].vertex_index]
            for p in me.polygons:
                p.material_index = Midx[p.index]
        me.validate(verbose=False)
        me.update()
        ob = bpy.data.objects.new(name, me)
        if coll_name:
            coll(coll_name).objects.link(ob)
        else:
            bpy.context.scene.collection.objects.link(ob)
        if recalc:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(me)
            bm.free()
        return ob

    @staticmethod
    def _fast_fill(me, Vv, Ff, Uv, Midx):
        """Direct RNA fill (much faster than from_pydata for large meshes)."""
        try:
            n_v = len(Vv)
            n_p = len(Ff)
            flat_v = np.empty(n_v * 3, dtype=np.float32)
            for i, p in enumerate(Vv):
                flat_v[i * 3] = p[0]
                flat_v[i * 3 + 1] = p[1]
                flat_v[i * 3 + 2] = p[2]
            lt = np.fromiter((len(f) for f in Ff), dtype=np.int32, count=n_p)
            ls = np.empty(n_p, dtype=np.int32)
            ls[0] = 0
            np.cumsum(lt[:-1], out=ls[1:])
            n_l = int(lt.sum())
            lv = np.empty(n_l, dtype=np.int32)
            k = 0
            for f in Ff:
                for i in f:
                    lv[k] = i
                    k += 1
            uv2 = np.empty(n_l * 2, dtype=np.float32)
            for i, vi in enumerate(lv):
                uvv = Uv[vi]
                uv2[i * 2] = uvv[0]
                uv2[i * 2 + 1] = uvv[1]
            mi = np.asarray(Midx, dtype=np.int32)
            me.vertices.add(n_v)
            me.vertices.foreach_set("co", flat_v)
            me.loops.add(n_l)
            me.loops.foreach_set("vertex_index", lv)
            me.polygons.add(n_p)
            me.polygons.foreach_set("loop_start", ls)
            me.polygons.foreach_set("loop_total", lt)
            me.polygons.foreach_set("material_index", mi)
            me.update()
            lay = me.uv_layers.new(name="UVMap")
            lay.data.foreach_set("uv", uv2)
            me.update()
            return True
        except Exception as e:
            warn("fast mesh fill failed (%s); falling back to from_pydata" % e)
            return False

    def objects_per_mat(self, prefix, materials, coll_name=None, recalc=True):
        out = []
        for m in self.geos:
            if not self.has(m):
                continue
            sub = Comp()
            sub.geos[m] = self.geos[m]
            ob = sub.to_mesh(prefix + "_" + _safe(m), [m], coll_name, recalc=recalc)
            if ob:
                out.append(ob)
        return out


_SAFE_CACHE = {}


def _safe(s):
    return "".join(ch if (ch.isalnum() or ch in "_.-") else "_" for ch in s)


_MAT_CACHE = {}


def _mat(name):
    m = _MAT_CACHE.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        warn("missing material created: " + name)
    _MAT_CACHE[name] = m
    return m


def mat(name):
    return _mat(name)


# ---------------------------------------------------------------------------
# object level helpers
# ---------------------------------------------------------------------------

def smooth(obj, angle_deg=42.0, auto=True):
    try:
        with bpy.context.temp_override(object=obj, active_object=obj,
                                       selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            if auto:
                bpy.ops.object.shade_auto_smooth(angle=math.radians(angle_deg))
            else:
                bpy.ops.object.shade_smooth()
    except Exception as e:
        try:
            for p in obj.data.polygons:
                p.use_smooth = True
        except Exception:
            pass
        warn("smooth failed for %s: %s" % (obj.name, e))
    return obj


def flat(obj):
    try:
        with bpy.context.temp_override(object=obj, active_object=obj,
                                       selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            bpy.ops.object.shade_flat()
    except Exception:
        for p in obj.data.polygons:
            p.use_smooth = False
    return obj


def apply_modifiers(obj):
    try:
        with bpy.context.temp_override(object=obj, active_object=obj,
                                       selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            for md in list(obj.modifiers):
                bpy.ops.object.modifier_apply(modifier=md.name)
    except Exception as e:
        warn("modifier apply failed %s: %s" % (obj.name, e))
    return obj


def add_mod(obj, mtype, **kw):
    md = obj.modifiers.new(mtype.lower() + "_", mtype)
    for k, v in kw.items():
        try:
            setattr(md, k, v)
        except Exception:
            warn("mod prop %s.%s failed" % (mtype, k))
    return md


def decimate(obj, ratio):
    if ratio >= 0.999:
        return obj
    add_mod(obj, 'DECIMATE', ratio=ratio)
    return apply_modifiers(obj)


def triangulate_obj(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method='BEAUTY',
                          ngon_method='BEAUTY')
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def set_vertex_colors(obj, fn, name="Col", domain='POINT'):
    """fn(x, y, z, nx, ny, nz) -> (r, g, b) in 0..1 written to a colour attribute."""
    me = obj.data
    if domain == 'POINT':
        ca = me.color_attributes.new(name, 'BYTE_COLOR', 'POINT')
        normals = [tuple(p.normal) for p in me.polygons]
        vert_norm = {}
        for p in me.polygons:
            for vi in p.vertices:
                vert_norm.setdefault(vi, [0.0, 0.0, 0.0])
                for k in range(3):
                    vert_norm[vi][k] += normals[p.index][k]
        nme = me.vertices
        for i, v in enumerate(nme):
            nrm = vert_norm.get(i, (0, 0, 1))
            ln = (nrm[0] ** 2 + nrm[1] ** 2 + nrm[2] ** 2) ** 0.5 or 1.0
            c = fn(v.co.x, v.co.y, v.co.z, nrm[0] / ln, nrm[1] / ln, nrm[2] / ln)
            ca.data[i].color = (clamp(c[0], 0, 1), clamp(c[1], 0, 1),
                                clamp(c[2], 0, 1), 1.0)
    else:
        ca = me.color_attributes.new(name, 'BYTE_COLOR', 'CORNER')
        for li, loop in enumerate(me.loops):
            v = me.vertices[loop.vertex_index].co
            nrm = me.polygons[loop.polygon_index].normal
            c = fn(v.x, v.y, v.z, nrm.x, nrm.y, nrm.z)
            ca.data[li].color = (clamp(c[0], 0, 1), clamp(c[1], 0, 1),
                                 clamp(c[2], 0, 1), 1.0)
    me.update()
    return obj


def join(objs, name, coll_name=None, remove=True):
    """Join mesh objects, baking world transforms. Uses the native operator
    (reliable) with a bmesh fallback."""
    objs = [o for o in objs if o is not None and o.type == 'MESH']
    if not objs:
        return None
    if len(objs) == 1:
        o = objs[0]
        o.name = name
        if coll_name:
            link_only(o, coll(coll_name))
        return o
    target = objs[0]
    try:
        bpy.context.view_layer.update()
        with bpy.context.temp_override(active_object=target,
                                       selected_objects=objs,
                                       selected_editable_objects=objs):
            bpy.ops.object.join()
        target.name = name
        if coll_name:
            link_only(target, coll(coll_name))
        return target
    except Exception as e:
        warn("join operator failed (%s); using bmesh merge" % e)
    # ---- bmesh fallback -------------------------------------------------
    me = bpy.data.meshes.new(name)
    slot = {}
    big = bmesh.new()
    uvlayer = None
    for o in objs:
        tmp = o.data.copy()
        tmp.transform(o.matrix_world)
        sub = bmesh.new()
        sub.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
        suv = sub.loops.layers.uv.active
        for f in sub.faces:
            mm = o.data.materials[f.material_index] if f.material_index < len(o.data.materials) else None
            key = mm.name if mm else "__none__"
            if key not in slot:
                if mm:
                    me.materials.append(mm)
                slot[key] = len(me.materials)
            f.material_index = slot[key]
        if uvlayer is None:
            uvlayer = big.loops.layers.uv.new(suv.name if suv else "UVMap")
        tgt_uv = big.loops.layers.uv.active
        vmap = {}
        for v in sub.verts:
            vmap[v.index] = big.verts.new(v.co)
        for f in sub.faces:
            try:
                nf = big.faces.new([vmap[v.index] for v in f.verts])
            except ValueError:
                continue
            nf.material_index = f.material_index
            nf.smooth = f.smooth
            if suv and tgt_uv:
                for lk, loop in enumerate(f.loops):
                    nf.loops[lk][tgt_uv].uv = loop[suv].uv
        sub.free()
        if remove:
            bd = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if bd.users == 0:
                bpy.data.meshes.remove(bd)
    big.normal_update()
    big.to_mesh(me)
    big.free()
    ob = bpy.data.objects.new(name, me)
    (coll(coll_name) if coll_name else bpy.context.scene.collection).objects.link(ob)
    return ob


def move_obj(obj, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    obj.location = Vector(loc)
    obj.rotation_euler = Euler((rot[0], rot[1], rot[2]), 'XYZ')
    s = scale if isinstance(scale, (tuple, list)) else (scale, scale, scale)
    obj.scale = Vector(s)
    return obj


def transform_apply(obj):
    try:
        with bpy.context.temp_override(object=obj, active_object=obj,
                                       selected_objects=[obj],
                                       selected_editable_objects=[obj]):
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    except Exception as e:
        warn("transform_apply failed %s: %s" % (obj.name, e))
    return obj


def transform_apply_all(objects=None):
    objs = [o for o in (objects or bpy.context.scene.objects) if o.type in ('MESH', 'EMPTY')]
    try:
        with bpy.context.temp_override(active_object=objs[0],
                                       selected_objects=objs,
                                       selected_editable_objects=objs,
                                       objects=objs):
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    except Exception as e:
        warn("transform_apply_all failed: %s" % e)
    return objs


def rename(obj, name):
    obj.name = name
    if obj.data and obj.data.name.startswith(obj.name) is False:
        pass
    return obj


# ---------------------------------------------------------------------------
# curve-ish sampling helper
# ---------------------------------------------------------------------------

def _sample_curve(vals, t):
    """Linear sample of a list of numbers or (pos, value) pairs at t in 0..1."""
    if callable(vals):
        return vals(t)
    if vals and isinstance(vals[0], (tuple, list)):
        pos = [p[0] for p in vals]
        v = [p[1] for p in vals]
        t = clamp(t, 0, 1)
        for i in range(len(pos) - 1):
            if t <= pos[i + 1]:
                f = 0 if pos[i + 1] == pos[i] else (t - pos[i]) / (pos[i + 1] - pos[i])
                return lerp(v[i], v[i + 1], f)
        return v[-1]
    n = len(vals)
    if n == 1:
        return vals[0]
    f = clamp(t, 0, 1) * (n - 1)
    i = int(f)
    if i >= n - 1:
        return vals[-1]
    return lerp(vals[i], vals[i + 1], f - i)


def height_profile(stops, t):
    return _sample_curve(stops, t)


def blob(fn_noise, base_r, seed_off=0.0):
    def f(u, v, th, phi):
        x = math.cos(th) * math.sin(phi)
        y = math.sin(th) * math.sin(phi)
        z = math.cos(phi)
        return 1.0 + fn_noise(x * 1.6 + seed_off, y * 1.6, z * 1.6)
    return f


# ---------------------------------------------------------------------------
# scene helpers
# ---------------------------------------------------------------------------

def clear_scene(keep_world=True):
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for cu in list(bpy.data.curves):
        if cu.users == 0:
            bpy.data.curves.remove(cu)
    for c in list(bpy.data.collections):
        if c.name != "MasterCollection" and len(c.objects) == 0 and len(c.children) == 0:
            bpy.data.collections.remove(c)
    if not keep_world:
        for w in list(bpy.data.worlds):
            if w.users == 0:
                bpy.data.worlds.remove(w)


def purge_orphans():
    for coll_ in list(bpy.data.collections):
        if coll_.users == 0:
            bpy.data.collections.remove(coll_)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for im in list(bpy.data.images):
        if im.users == 0 and not im.name.startswith("Render Result"):
            try:
                bpy.data.images.remove(im)
            except Exception:
                pass


def obj_count():
    return len(bpy.data.objects)


def tri_count(objs=None):
    total = 0
    for o in (objs or bpy.context.scene.objects):
        if o.type == 'MESH':
            for p in o.data.polygons:
                total += max(0, len(p.vertices) - 2)
    return total


# ---------------------------------------------------------------------------
# scalar 3D noise (pure python, deterministic) - for per-vertex organic work
# ---------------------------------------------------------------------------

def _h3(i, j, k, seed):
    n = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (int(seed) * 3266489917)
    n = (n ^ (n >> 13)) * 1274126177
    n ^= n >> 16
    return (n & 0xFFFFFF) / float(0x1000000)


def _sm(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def noise3(x, y, z, seed=0):
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    fx, fy, fz = _sm(x - ix), _sm(y - iy), _sm(z - iz)
    c000 = _h3(ix, iy, iz, seed)
    c100 = _h3(ix + 1, iy, iz, seed)
    c010 = _h3(ix, iy + 1, iz, seed)
    c110 = _h3(ix + 1, iy + 1, iz, seed)
    c001 = _h3(ix, iy, iz + 1, seed)
    c101 = _h3(ix + 1, iy, iz + 1, seed)
    c011 = _h3(ix, iy + 1, iz + 1, seed)
    c111 = _h3(ix + 1, iy + 1, iz + 1, seed)
    x00 = c000 + (c100 - c000) * fx
    x10 = c010 + (c110 - c010) * fx
    x01 = c001 + (c101 - c001) * fx
    x11 = c011 + (c111 - c011) * fx
    y0 = x00 + (x10 - x00) * fy
    y1 = x01 + (x11 - x01) * fy
    return y0 + (y1 - y0) * fz


def fbm3(x, y, z, octaves=4, lac=2.05, gain=0.5, seed=0):
    a, t, f, out = 1.0, 0.0, 1.0, 0.0
    for i in range(octaves):
        out += a * noise3(x * f, y * f, z * f, seed + 13 * i)
        t += a
        a *= gain
        f *= lac
    return out / t


def ridged3(x, y, z, octaves=4, seed=0):
    v = fbm3(x, y, z, octaves=octaves, seed=seed)
    r = 1.0 - abs(v * 2.0 - 1.0)
    return r * r


def pnoise(x, y, seed=0):
    """Scalar 2D value noise."""
    ix, iy = int(math.floor(x)), int(math.floor(y))
    fx, fy = _sm(x - ix), _sm(y - iy)
    a = _h3(ix, iy, 0, seed)
    b = _h3(ix + 1, iy, 0, seed)
    c = _h3(ix, iy + 1, 0, seed)
    d = _h3(ix + 1, iy + 1, 0, seed)
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fast_mesh(name, V_, F_, UV_, material, colors=None, coll_name=None,
              smooth=True, mat=None):
    """Build a single-material mesh straight from numpy/python arrays."""
    import numpy as np
    n_v = len(V_)
    n_p = len(F_)
    flat_v = np.ascontiguousarray(
        np.asarray(V_, dtype=np.float32).reshape(-1), dtype=np.float32)
    F_ = np.asarray(F_, dtype=np.int64)
    lt = np.full(n_p, F_.shape[1], dtype=np.int32)
    ls = (np.arange(n_p, dtype=np.int32) * F_.shape[1]).astype(np.int32)
    lv = F_.reshape(-1).astype(np.int32)
    uv_v = np.asarray(UV_, dtype=np.float32).reshape(-1, 2)
    uv2 = np.ascontiguousarray(uv_v[F_.reshape(-1)].reshape(-1), dtype=np.float32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n_v)
    me.vertices.foreach_set("co", flat_v)
    me.loops.add(len(lv))
    me.loops.foreach_set("vertex_index", lv)
    me.polygons.add(n_p)
    me.polygons.foreach_set("loop_start", ls)
    me.polygons.foreach_set("loop_total", lt)
    me.materials.append(mat if mat is not None else _mat(material))
    me.polygons.foreach_set("material_index", np.zeros(n_p, dtype=np.int32))
    me.update()
    lay = me.uv_layers.new(name="UVMap")
    lay.data.foreach_set("uv", uv2)
    if colors is not None:
        ca = me.color_attributes.new("Col", 'BYTE_COLOR', 'POINT')
        c = np.asarray(colors, dtype=np.float32).reshape(n_v, 3)
        buf = np.ones((n_v, 4), dtype=np.float32)
        buf[:, :3] = np.clip(c, 0, 1)
        ca.data.foreach_set("color", buf.reshape(-1))
    me.update()
    ob = bpy.data.objects.new(name, me)
    (coll(coll_name) if coll_name else bpy.context.scene.collection).objects.link(ob)
    if smooth:
        try:
            for p in me.polygons:
                p.use_smooth = True
        except Exception:
            pass
    return ob
