"""Natural stones: weathered garden rocks, flat stepping stones, curbs.

Rocks are built as displaced/ faceted ellipsoid shells (organic, never boxes)
and receive vertex colours that drive moss on upward, shaded faces.
"""
import math
import random

from . import util as U
from .util import V


def _dir(th, phi):
    return (math.cos(th) * math.sin(phi), math.sin(th) * math.sin(phi), math.cos(phi))


def rock(comp, mat, center, radius, seed=0, squash=0.78, style='natural',
         facets=6, lumps=0.30, strata=0.0, uv_scale=0.55, seg=22, ring=13,
         flatten_bottom=0.62, elong=(1.0, 1.0)):
    """Add one natural-looking stone.

    style: 'natural' (rounded, eroded), 'angular' (chiselled wedge),
           'slab'   (flat bedding stone)
    """
    rng = random.Random(seed * 7919 + 13)
    ring = min(int(ring), max(6, int(seg * 0.8)))
    planes = []
    for i in range(facets):
        a = rng.uniform(0, math.pi * 2)
        z = rng.uniform(-0.75, 0.95)
        s = math.sqrt(max(1e-6, 1 - z * z))
        planes.append(((math.cos(a) * s, math.sin(a) * s, z),
                       rng.uniform(0.86, 1.06)))
    axis_yaw = rng.uniform(0, math.pi)
    ca, sa = math.cos(axis_yaw), math.sin(axis_yaw)

    def fn(u, v, th, phi):
        dx, dy, dz = _dir(th, phi)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        r = 1.0
        r += (U.fbm3(lx * 1.8, ly * 1.8, dz * 1.8, 4, seed=seed) - 0.5) * 2.0 * lumps
        r += (U.fbm3(lx * 5.5 + 3.1, ly * 5.5, dz * 5.5, 3, seed=seed + 5) - 0.5) * lumps * 0.75
        if strata:
            r += math.sin((lx * 2.0 + dz * 4.2) * 3.1 + strata * 2.0) * strata * 0.09
        if style == 'angular':
            poly = 1e9
            for (nx, ny, nz), h in planes:
                d = dx * nx + dy * ny + dz * nz
                if d > 0.06:
                    poly = min(poly, h / d)
            r = 0.42 * r + 0.58 * min(poly, 1.7)
        elif style == 'slab':
            r *= 1.0 + 0.10 * math.cos(phi * 2.0)
        # blend toward angular silhouette near the top for a "peak" reading
        return max(0.28, r)

    start = comp.mark(mat)
    comp.ellipsoid_deform(mat, center, radius, fn, seg=seg, ring=ring,
                          uv_scale=uv_scale)

    # comp geometry lives in world space, so every deformation below is done
    # about the stone's own centre and offset back afterwards.
    cx, cy = center[0], center[1]
    cz = center[2] if len(center) > 2 else 0.0

    def post(p):
        x, y, z = p[0] - cx, p[1] - cy, p[2] - cz
        x2, y2 = x, y
        if style == 'angular':
            # chamfer: pull extreme corners in slightly
            m = max(abs(x), abs(y)) + 1e-6
            k = 1.0 - 0.06 * (m / max(radius, 1e-4)) ** 3
            x2, y2 = x * k, y * k
        x2 *= elong[0]
        y2 *= elong[1]
        z2 = z * squash
        # flatten the underside so stones sit believably
        zmin = -radius * flatten_bottom * squash
        if z2 < zmin:
            z2 = zmin + (z2 - zmin) * 0.18
        return (cx + x2, cy + y2, cz + z2)

    comp.deform(mat, start, post)
    return comp


def flat_stone(comp, mat, center, r, seed=0, thickness=0.17, tilt=(0.0, 0.0),
               dome=0.22, uv_scale=0.8, seg=14, yaw=None):
    """Flat stepping stone with an irregular outline (paths, edging).

    Built as a closed solid: domed top face, flat underside, chamfered rim.
    """
    rng = random.Random(seed * 104729 + 7)
    seg = max(8, int(seg))
    k = rng.uniform(2.0, 4.4)
    ph = rng.uniform(0, 6.28)
    lobes = rng.uniform(0.11, 0.21)
    yaw = rng.uniform(0, math.pi) if yaw is None else yaw

    def outline(rad_scale):
        pts = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            rr = 1.0 + lobes * math.sin(a * k + ph) + 0.055 * math.sin(a * 7.3 - ph)
            rr += (U.pnoise(math.cos(a + yaw) * 2.2 + seed, math.sin(a + yaw) * 2.2, seed=seed) - 0.5) * 0.12
            rr *= rad_scale
            pts.append((center[0] + math.cos(a + yaw) * r * rr,
                        center[1] + math.sin(a + yaw) * r * rr))
        return pts

    gg = comp.g(mat)
    start = comp.mark(mat)
    zt = thickness * 0.5
    zb = -thickness * 0.5
    outer = outline(1.0)
    inset = outline(0.80)
    # domed top centre
    top_c = (center[0], center[1], center[2] + zt + dome * thickness)
    bot_c = (center[0], center[1], center[2] + zb)
    # top surface: centre -> inset ring -> outer rim (chamfer)
    for i in range(seg):
        i2 = (i + 1) % seg
        gg.add_face([top_c, (inset[i][0], inset[i][1], center[2] + zt * 1.02),
                     (inset[i2][0], inset[i2][1], center[2] + zt * 1.02)])
        gg.add_face([(inset[i][0], inset[i][1], center[2] + zt * 1.02),
                     (outer[i][0], outer[i][1], center[2] + zb * 0.30),
                     (outer[i2][0], outer[i2][1], center[2] + zb * 0.30),
                     (inset[i2][0], inset[i2][1], center[2] + zt * 1.02)])
        # skirt / underside
        gg.add_face([(outer[i][0], outer[i][1], center[2] + zb * 0.30),
                     (outer[i][0], outer[i][1], center[2] + zb),
                     (outer[i2][0], outer[i2][1], center[2] + zb),
                     (outer[i2][0], outer[i2][1], center[2] + zb * 0.30)])
        gg.add_face([bot_c, (outer[i2][0], outer[i2][1], center[2] + zb),
                     (outer[i][0], outer[i][1], center[2] + zb)])
    # micro surface noise on the walking face
    w = 0.045 * r

    def post(p):
        nz = U.pnoise(p[0] * 1.9 + seed * 1.3, p[1] * 1.9 - seed * 0.7, seed=seed + 4) - 0.5
        if p[2] > center[2] + zb * 0.6:
            return (p[0], p[1], p[2] + nz * w)
        return p
    comp.deform(mat, start, post)
    if tilt[0] or tilt[1]:
        c = V(*center)
        m = U.Matrix.Identity(4)
        m.translation = c
        rot = (U.Matrix.Rotation(tilt[1], 4, 'X') @ U.Matrix.Rotation(tilt[0], 4, 'Y'))
        mm = m @ rot @ m.inverted()
        comp.deform(mat, start, lambda p: tuple(mm @ V(p[0], p[1], p[2])))
    comp._retarget_triplanar(mat, None, uv_scale, (0.0, 0.0), from_index=start)
    return comp


def curb_stone(comp, mat, p0, p1, w=0.34, h=0.42, seed=0, uv_scale=0.8):
    """Edge kerb stone between two points (slightly irregular top)."""
    p0, p1 = V(p0), V(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-4:
        return comp
    mid = (p0 + p1) * 0.5
    ang = math.atan2(d.y, d.x)
    roll = U.R.uniform(-0.05, 0.05)
    m = U.Matrix.Translation(mid) @ U.Matrix.Rotation(ang, 4, 'Z')
    start = comp.mark(mat)
    comp.box_xform(mat, (0, 0, 0), (L, w, h), m, bevel=min(w, h) * 0.30, bseg=2,
                   uv_scale=uv_scale)
    rng = random.Random(seed * 7717 + 3)
    topv = h * 0.5
    j = rng.uniform(0.7, 1.25)

    mz = mid.z

    def post(p):
        # gently domed, worn top
        t = (p[2] - mz + topv) / max(2 * topv, 1e-6)
        bump = 0.035 * j * math.sin(math.pi * min(1.0, t)) if t > 0.72 else 0.0
        nz = U.pnoise(p[0] * 2.4 + seed, p[1] * 2.4 - seed, seed=seed) - 0.5
        return (p[0], p[1], p[2] + bump + nz * 0.03)
    comp.deform(mat, start, post)
    return comp


def cluster(comp, mat, center, n=5, scale=1.0, seed=0, spread=2.0,
            style='natural', squash=0.8, moss_side=0.0):
    """A traditional asymmetric stone grouping (one dominant stone)."""
    rng = random.Random(seed * 6151 + 11)
    cx, cy, cz = center
    main_r = scale * rng.uniform(0.85, 1.15)
    rock(comp, mat, (cx, cy, cz + main_r * squash * 0.45), main_r, seed=seed,
         squash=squash, style=style, elong=(rng.uniform(0.85, 1.25),
                                            rng.uniform(0.85, 1.25)))
    for i in range(n - 1):
        a = rng.uniform(0, math.pi * 2)
        d = spread * (0.55 + rng.uniform(0, 0.75))
        r = main_r * rng.uniform(0.28, 0.62)
        rock(comp, mat, (cx + math.cos(a) * d, cy + math.sin(a) * d,
                         cz + r * squash * 0.30), r, seed=seed + 31 * (i + 1),
             squash=squash * rng.uniform(0.7, 1.0),
             style=style if rng.random() < 0.6 else 'natural',
             elong=(rng.uniform(0.8, 1.3), rng.uniform(0.8, 1.3)))
    return comp


def stone_colors(obj, moss=1.0, seed=0, moss_hue=(0.075, 0.205, 0.055),
                 base=(1.05, 1.04, 1.0), crevice_dark=0.62, wet=0.0):
    """Vertex colours: moss on top/shaded faces, dirt in crevices."""
    m = U.clamp

    def fn(x, y, z, nx, ny, nz):
        up = max(0.0, nz)
        shade = U.smoothstep(0.85, 0.15, nz)          # downward/shaded bias
        cav = U.fbm3(x * 1.3, y * 1.3, z * 1.3, 3, seed=seed + 3)
        patch = U.fbm3(x * 0.55 + 7.0, y * 0.55 - 4.0, z * 0.55, 4, seed=seed + 9)
        moss_amt = U.clamp((up * 0.75 + shade * 0.35) *
                           U.smoothstep(0.40, 0.72, patch) * moss, 0, 1)
        dirt = U.clamp((0.55 - cav) * 0.9, 0, 1)
        r = base[0] * (1 - dirt * 0.30) * (1 - moss_amt * 0.86) + moss_hue[0] * moss_amt
        g = base[1] * (1 - dirt * 0.34) * (1 - moss_amt * 0.72) + moss_hue[1] * moss_amt
        b = base[2] * (1 - dirt * 0.40) * (1 - moss_amt * 0.86) + moss_hue[2] * moss_amt
        if wet:
            k = wet * m((0.35 - nz) * 2.2, 0, 1)
            r *= (1 - k * 0.45)
            g *= (1 - k * 0.42)
            b *= (1 - k * 0.35)
        return (r, g, b)
    return U.set_vertex_colors(obj, fn)


def plain_tint(obj, tint=(1.0, 1.0, 1.0), noise=0.0, seed=0):
    def fn(x, y, z, nx, ny, nz):
        n = 1.0 + (U.pnoise(x * 0.8 + seed, y * 0.8 - seed, seed=seed) - 0.5) * noise
        return (tint[0] * n, tint[1] * n, tint[2] * n)
    return U.set_vertex_colors(obj, fn)
