"""
garden_nature.py -- organic landscape for the Japanese pagoda garden.

Entry point: build(kit)

Creates cherry, maple and pine trees, bamboo groves, mossy rocks, the koi-pond
shoreline, waterfall boulders, the raked zen garden, stone path, ferns/grasses,
lily pads, fallen petals and the distant forested horizon.

All geometry is batched per material in garden_kit; the caller finalizes.
"""

import math
import random
from mathutils import Vector

TAU = math.tau


def V(p):
    return Vector(p)


def clamp(x, a, b):
    return a if x < a else (b if x > b else x)


def lerp(a, b, t):
    return a + (b - a) * t


def mixc(c0, c1, t):
    return (lerp(c0[0], c1[0], t), lerp(c0[1], c1[1], t),
            lerp(c0[2], c1[2], t), 1.0)


def jitter(rng, amt):
    return (rng.uniform(-amt, amt), rng.uniform(-amt, amt), rng.uniform(-amt, amt))


def ground(x, y):
    return kit_ref.ground_height(x, y)


kit_ref = None


# ---------------------------------------------------------------------------
# Curves and branch tubes
# ---------------------------------------------------------------------------

def arc_points(start, direction, length, n=4, bow=(0, 0, 0), wiggle=0.0, rng=None,
               up_bias=0.0):
    d = V(direction).normalized()
    side = d.cross(V((0, 0, 1)))
    if side.length < 1e-4:
        side = d.cross(V((1, 0, 0)))
    side.normalize()
    bowv = V(bow)
    pts = []
    for i in range(n):
        t = i / (n - 1.0)
        p = V(start) + d * (length * t) + bowv * (math.sin(math.pi * t) * t)
        p += V((0, 0, up_bias * length * t * t))
        if wiggle and rng is not None:
            w = wiggle * math.sin(math.pi * t) * t
            p += V((rng.uniform(-w, w), rng.uniform(-w, w), rng.uniform(-w, w)))
        pts.append(tuple(p))
    return pts


def tube_taper(kit, B, pts, r0, r1, sides=5, color=(1, 1, 1), smooth=True):
    radii = [lerp(r0, r1, (i / max(len(pts) - 1, 1)) ** 0.85)
             for i in range(len(pts))]
    kit.tube(B, pts, radii, sides=sides, color=color, uv_scale=0.45,
             cap=True, smooth=smooth)


def branch(kit, B_bark, start, direction, length, r0, r1, depth, rng,
           tips, max_children=2, canopy_push=0.35, sides=5):
    """Grow a tapered curved branch recursively; record its tip."""
    bow = V((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
             rng.uniform(0.2, 0.9))) * length * 0.22
    pts = arc_points(start, direction, length, n=4, bow=bow,
                     wiggle=0.08 * length, rng=rng,
                     up_bias=canopy_push * 0.25)
    tube_taper(kit, B_bark, pts, r0, r1, sides=sides)
    end = V(pts[-1])
    if depth <= 0:
        tips.append(tuple(end))
        return [tuple(end)]
    tang = (V(pts[-1]) - V(pts[-2])).normalized()
    all_tips = []
    nch = rng.randint(1, max_children)
    for i in range(nch):
        t = rng.uniform(0.55, 0.98)
        idx = min(len(pts) - 1, max(1, int(t * (len(pts) - 1))))
        p = V(pts[idx])
        spread = rng.uniform(-1.0, 1.0)
        side = tang.cross(V((0, 0, 1)))
        if side.length < 1e-4:
            side = tang.cross(V((1, 0, 0)))
        side.normalize()
        nd = (tang * rng.uniform(0.35, 0.7)
              + side * spread * rng.uniform(0.35, 0.8)
              + V((0, 0, rng.uniform(0.25, 0.65)))).normalized()
        all_tips += branch(kit, B_bark, p, nd, length * rng.uniform(0.52, 0.72),
                           r0 * rng.uniform(0.42, 0.6), r1 * 0.6, depth - 1,
                           rng, tips, max_children=max(1, max_children - 1),
                           sides=max(3, sides - 1))
    return all_tips


def trunk(kit, B_bark, x, y, height, r0, r1, rng, lean=(0, 0)):
    base = kit.ground_height(x, y) - 0.23
    n = 5
    pts = []
    for i in range(n):
        t = i / (n - 1.0)
        px = x + lean[0] * height * (t ** 1.7) + math.sin(t * 4.3 + rng.random() * 6) * 0.10
        py = y + lean[1] * height * (t ** 1.7) + math.cos(t * 3.7 + rng.random() * 6) * 0.10
        pz = base + height * t
        pts.append((px, py, pz))
    tube_taper(kit, B_bark, pts, r0, r1, sides=7)
    # root flare
    for k in range(5):
        a = TAU * k / 5 + rng.uniform(-0.3, 0.3)
        root_pts = [(x, y, base + 0.24),
                    (x + math.cos(a) * .55, y + math.sin(a) * .55, base + 0.08),
                    (x + math.cos(a) * 1.05, y + math.sin(a) * 1.05, base - 0.05)]
        tube_taper(kit, B_bark, root_pts, r0 * 0.33, r0 * 0.09, sides=4)
    return pts[-1], base


# ---------------------------------------------------------------------------
# Blossom / foliage puffs
# ---------------------------------------------------------------------------

def foliage_card(kit, batch, center, normal, width, height, rng,
                  bend=0.10, up_hint=(0, 0, 1), rot_limit=0.75):
    """A double-sided alpha-cutout foliage cluster card with gentle curvature."""
    n = V(normal).normalized()
    hint = V(up_hint)
    if abs(n.dot(hint)) > 0.94:
        hint = V((1, 0, 0)) if abs(n.x) < 0.9 else V((0, 1, 0))
    side = hint.cross(n)
    if side.length < 1e-4:
        side = V((1, 0, 0)).cross(n)
    side.normalize()
    up = n.cross(side).normalized()
    rot = rng.uniform(-rot_limit, rot_limit)
    ca, sa = math.cos(rot), math.sin(rot)
    side2 = side * ca + up * sa
    up2 = -side * sa + up * ca
    verts, uvs = [], []
    for j in range(3):
        v = (j - 1) * 0.5
        for i in range(3):
            u = (i - 1) * 0.5
            bulge = bend * (1.0 - (u * 2) ** 2) * (1.0 - (v * 2) ** 2)
            p = V(center) + side2 * (u * width) + up2 * (v * height) + n * bulge
            # soft petal-like silhouette edges in the plane
            p += n * rng.uniform(-0.008, 0.008)
            verts.append(tuple(p))
            uvs.append((i / 2.0, j / 2.0))
    faces = []
    for j in range(2):
        for i in range(2):
            a = j * 3 + i
            faces.append((a, a + 1, a + 4, a + 3))
    batch.add(verts, faces, uvs=uvs,
              cols=[(1, 1, 1, 1)] * len(verts), smooth=True)


CHERRY_COLS = [
    (0.92, 0.50, 0.58, 1.0),
    (0.98, 0.62, 0.68, 1.0),
    (0.86, 0.38, 0.48, 1.0),
    (1.00, 0.74, 0.78, 1.0),
    (0.74, 0.26, 0.38, 1.0),
    (1.00, 0.82, 0.84, 1.0),
]


def blossom_flower(kit, B, pos, normal, size, rng, color):
    """A small five-petal cherry blossom star (solid geometry, 10 tris)."""
    n = V(normal).normalized()
    t1 = n.cross(V((0, 0, 1)))
    if t1.length < 1e-4:
        t1 = n.cross(V((1, 0, 0)))
    t1.normalize()
    t2 = n.cross(t1).normalized()
    rot = rng.uniform(0, TAU)
    ca, sa = math.cos(rot), math.sin(rot)
    verts = [tuple(V(pos))]
    cols = [(1.0, 0.86, 0.87, 1.0)]
    for i in range(10):
        a = TAU * i / 10 + math.pi / 10
        rr = size * (1.0 if i % 2 == 0 else 0.38)
        u = math.cos(a) * rr
        v = math.sin(a) * rr
        uu, vv = u * ca - v * sa, u * sa + v * ca
        verts.append(tuple(V(pos) + t1 * uu + t2 * vv + n * (0.004 if i % 2 == 0 else 0.0)))
        c = mixc(color, (1.0, 0.93, 0.94, 1.0), 0.35 if i % 2 == 0 else 0.15)
        cols.append(c)
    faces = [(0, i + 1, ((i + 1) % 10) + 1) for i in range(10)]
    uvs = [(0.5, 0.5)] * 11
    B.add(verts, faces, uvs=uvs, cols=cols, smooth=True)


def blossom_clouds(kit, B, tips, canopy_c, rng, canopy_r=(4.6, 4.2, 2.2),
                   n_puff=120, n_card=260, seed=0):
    """Alpha blossom sprays wrapped around a light 3D volume for depth."""
    # the painted sprays carry the whole canopy (no balloon geometry)
    # layered alpha blossom sprays: the visual canopy mass
    for i in range(n_card):
        if rng.random() < 0.62 and tips:
            tip = tips[rng.randrange(len(tips))]
            p = V(tip) + V((rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2),
                            rng.uniform(-0.7, 1.0)))
        else:
            ang = rng.uniform(0, TAU)
            rad = rng.uniform(0.25, 0.96)
            p = V((canopy_c[0] + math.cos(ang) * canopy_r[0] * rad,
                   canopy_c[1] + math.sin(ang) * canopy_r[1] * rad,
                   canopy_c[2] + rng.uniform(-canopy_r[2] * 0.8,
                                             canopy_r[2] * 0.95)))
        nrm = V((p[0] - canopy_c[0], p[1] - canopy_c[1] + rng.uniform(-1.5, 1.5),
                 p[2] - canopy_c[2] + rng.uniform(1.0, 2.5))).normalized()
        size = rng.uniform(1.3, 2.1) if rng.random() < 0.45 else rng.uniform(0.9, 1.45)
        foliage_card(kit, kit.batch("blossom_card"), tuple(p), tuple(nrm),
                     size, size, rng, bend=0.09,
                     up_hint=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0),
                     rot_limit=0.8)
    # no solid blossoms: the painted sprays carry the whole canopy


# ---------------------------------------------------------------------------
# Cherry trees
# ---------------------------------------------------------------------------

def cherry_tree(kit, B, x, y, seed=0):
    rng = random.Random(seed)
    g = kit.ground_height(x, y)
    h = rng.uniform(3.0, 3.8)
    lean = (rng.uniform(-0.10, 0.10), rng.uniform(-0.08, 0.08))
    top, base = trunk(kit, B["bark"], x, y, h, rng.uniform(0.34, 0.42),
                      rng.uniform(0.20, 0.26), rng, lean=lean)
    tips = []
    nprim = rng.randint(5, 6)
    for i in range(nprim):
        a = TAU * i / nprim + rng.uniform(-0.45, 0.45)
        out = (math.cos(a), math.sin(a), 0.0)
        up = rng.uniform(0.5, 0.95)
        d = (out[0] * 0.72, out[1] * 0.72, up)
        st = V(top) + V((0, 0, -rng.uniform(0.45, 1.0)))
        branch(kit, B["bark"], tuple(st), d, rng.uniform(2.7, 3.5),
               rng.uniform(0.14, 0.18), rng.uniform(0.06, 0.09), 3, rng,
               tips, max_children=3, sides=6)
    # extra crown branches straight up
    for i in range(3):
        a = rng.uniform(0, TAU)
        d = (math.cos(a) * 0.4, math.sin(a) * 0.4, rng.uniform(1.0, 1.4))
        branch(kit, B["bark"], tuple(V(top) + V((0, 0, 0.2))), d,
               rng.uniform(1.9, 2.8), 0.11, 0.05, 2, rng, tips,
               max_children=2, sides=5)
    canopy_c = (x + rng.uniform(-0.6, 0.6), y + rng.uniform(-0.6, 0.6),
                g + h + rng.uniform(2.2, 2.9))
    blossom_clouds(kit, B["blossom"], tips, canopy_c, rng,
                   canopy_r=(4.3, 3.9, 2.2), n_puff=0, n_card=430,
                   seed=seed * 13 + 7)
    # mossy root mound
    kit.sphere(B["moss"], (x, y, g + 0.05), rng.uniform(0.55, 0.85),
               subdiv=2, scale=(1.0, 1.0, 0.16), wobble=0.22,
               color=(0.12, 0.20, 0.07, 1.0), smooth=True)


# ---------------------------------------------------------------------------
# Maple trees + leaf cards
# ---------------------------------------------------------------------------

MAPLE_RED = [
    (0.52, 0.035, 0.035, 1.0),
    (0.68, 0.08, 0.035, 1.0),
    (0.78, 0.16, 0.035, 1.0),
    (0.40, 0.025, 0.045, 1.0),
    (0.60, 0.05, 0.02, 1.0),
    (0.85, 0.24, 0.05, 1.0),
]


def maple_leaf(kit, B, pos, normal, size, rng, color):
    n = V(normal).normalized()
    t1 = n.cross(V((0, 0, 1)))
    if t1.length < 1e-4:
        t1 = n.cross(V((1, 0, 0)))
    t1.normalize()
    t2 = n.cross(t1).normalized()
    rot = rng.uniform(0, TAU)
    def pt(u, v):
        return tuple(V(pos) + (t1 * u + t2 * v).normalized() * 1.0 if False else V(pos) + t1 * u + t2 * v)
    # five-lobed maple leaf
    lobes = [(-0.95, 0.13), (-0.52, 0.42), (-0.3, 0.15), (-0.16, 0.5),
             (0.0, 0.16), (0.16, 0.5), (0.3, 0.15), (0.52, 0.42),
             (0.95, 0.13), (0.25, -0.18), (-0.25, -0.18)]
    ca, sa = math.cos(rot), math.sin(rot)
    verts = []
    for (u, v) in lobes:
        uu = (u * ca - v * sa) * size
        vv = (u * sa + v * ca) * size
        verts.append(tuple(V(pos) + t1 * uu + t2 * vv + n * rng.uniform(-0.01, 0.008)))
    center = tuple(V(pos) + n * 0.008)
    faces = []
    cnt = len(verts)
    for i in range(cnt - 1):
        faces.append((i, i + 1, cnt))
    faces.append((cnt - 1, 0, cnt))
    cols = []
    for i in range(cnt):
        cc = mixc((color[0] * 0.75, color[1] * 0.7, color[2] * 0.7, 1),
                  color, (i + 1) / (cnt + 1))
        cols.append(cc)
    cols.append(color)
    uvs = [(0.5, 0.5)] * (cnt + 1)
    B.add(verts + [center], faces, uvs=uvs, cols=cols, smooth=True)


def maple_tree(kit, B, x, y, seed=0):
    rng = random.Random(seed)
    g = kit.ground_height(x, y)
    h = rng.uniform(2.2, 2.9)
    top, base = trunk(kit, B["bark"], x, y, h, rng.uniform(0.25, 0.32),
                      rng.uniform(0.14, 0.19), rng,
                      lean=(rng.uniform(-0.18, 0.18), rng.uniform(-0.15, 0.15)))
    tips = []
    nprim = rng.randint(5, 6)
    for i in range(nprim):
        a = TAU * i / nprim + rng.uniform(-0.4, 0.4)
        d = (math.cos(a) * 0.82, math.sin(a) * 0.82, rng.uniform(0.35, 0.7))
        st = V(top) + V((0, 0, -rng.uniform(0.25, 0.8)))
        branch(kit, B["bark"], tuple(st), d, rng.uniform(2.1, 3.0),
               rng.uniform(0.10, 0.14), rng.uniform(0.04, 0.06), 3, rng,
               tips, max_children=3, sides=5)
    canopy_c = (x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5),
                g + h + rng.uniform(1.7, 2.3))
    # painted sprays carry the maple canopy
    # layered alpha maple sprays
    ncard = 390
    for i in range(ncard):
        if rng.random() < 0.58 and tips:
            tip = tips[rng.randrange(len(tips))]
            p = V(tip) + V((rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4),
                            rng.uniform(-0.9, 1.0)))
        else:
            ang = rng.uniform(0, TAU)
            rad = rng.uniform(0.3, 0.98)
            p = V((canopy_c[0] + math.cos(ang) * 3.2 * rad,
                   canopy_c[1] + math.sin(ang) * 3.0 * rad,
                   canopy_c[2] + rng.uniform(-1.3, 1.5)))
        nrm = V((p[0] - canopy_c[0], p[1] - canopy_c[1] + rng.uniform(-1.5, 1.5),
                 p[2] - canopy_c[2] + rng.uniform(1.0, 2.2))).normalized()
        size = rng.uniform(1.15, 1.95) if rng.random() < 0.45 else rng.uniform(0.7, 1.25)
        foliage_card(kit, B["maple_card"], tuple(p), tuple(nrm),
                     size, size, rng, bend=0.12,
                     up_hint=(rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 1.0),
                     rot_limit=0.95)
    # actual modeled maple leaves in front for close-up detail
    for i in range(220):
        if tips and rng.random() < 0.55:
            p = V(tips[rng.randrange(len(tips))]) + V(
                (rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4),
                 rng.uniform(-0.9, 1.0)))
        else:
            ang = rng.uniform(0, TAU)
            rad = rng.uniform(0.65, 0.98)
            p = V((canopy_c[0] + math.cos(ang) * 3.1 * rad,
                   canopy_c[1] + math.sin(ang) * 2.9 * rad,
                   canopy_c[2] + rng.uniform(-1.1, 1.4)))
        nrm = V((p[0] - canopy_c[0], p[1] - canopy_c[1],
                 p[2] - canopy_c[2] + 1.4)).normalized()
        col = rng.choice(MAPLE_RED)
        if rng.random() < 0.25:
            col = (0.80, 0.21, 0.03, 1.0)
        maple_leaf(kit, B["maple"], tuple(p), tuple(nrm),
                   rng.uniform(0.055, 0.09), rng, col)
    # clipped mossy base
    kit.sphere(B["moss"], (x, y, g + 0.04), 0.55, subdiv=2,
               scale=(1.0, 1.0, 0.14), color=(0.13, 0.22, 0.075, 1.0),
               smooth=True)


# ---------------------------------------------------------------------------
# Pines
# ---------------------------------------------------------------------------

PINE_COLS = [(0.055, 0.115, 0.055, 1.0), (0.085, 0.16, 0.06, 1.0),
             (0.12, 0.20, 0.09, 1.0), (0.045, 0.085, 0.045, 1.0)]


def needle(kit, B, base, direction, length, rng, color, facing=(0, 0, 1)):
    d = V(direction).normalized()
    side = d.cross(V(facing))
    if side.length < 1e-5:
        side = d.cross(V((1, 0, 0)))
    side.normalize()
    w = length * rng.uniform(0.06, 0.13)
    b = V(base)
    tip = b + d * length
    verts = [tuple(b - side * w), tuple(b + side * w), tuple(tip)]
    B.add(verts, [(0, 1, 2)], uvs=[(0, 0), (1, 0), (0.5, 1)],
          cols=[color, color, color], smooth=True)


def pine_tree(kit, B, x, y, seed=0):
    rng = random.Random(seed)
    g = kit.ground_height(x, y)
    h = rng.uniform(2.4, 3.2)
    top, base = trunk(kit, B["bark"], x, y, h, rng.uniform(0.22, 0.28),
                      rng.uniform(0.12, 0.17), rng,
                      lean=(rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15)))
    # a deliberately gnarled, outward-leaning trunk
    pads = []
    n_pad = rng.randint(7, 9)
    for i in range(n_pad):
        a = TAU * rng.random()
        dist = rng.uniform(0.8, 2.6)
        pz = g + h + rng.uniform(-0.4, 2.7)
        p = (x + math.cos(a) * dist, y + math.sin(a) * dist, pz)
        # short branch to the pad
        branch(kit, B["bark"], tuple(V(p) - V((math.cos(a) * dist * 0.55,
                                              math.sin(a) * dist * 0.55, 0.7))),
               (math.cos(a), math.sin(a), rng.uniform(0.1, 0.4)),
               dist * 0.75, 0.075, 0.028, 1, rng, [], max_children=1, sides=4)
        pads.append(p)
    for pi, p in enumerate(pads):
        rr = rng.uniform(0.55, 1.0)
        core = mixc(PINE_COLS[0], PINE_COLS[2], rng.random() * 0.4)
        # a few modeled needles break up the silhouette near the camera
        for j in range(26):
            ang = TAU * j / 46 + rng.uniform(-0.24, 0.24)
            rad = rng.uniform(0.35, 1.15) * rr
            d = (math.cos(ang), math.sin(ang), rng.uniform(-0.3, 0.5))
            needle(kit, B["pine"], (p[0] + math.cos(ang) * rad * 0.4,
                                     p[1] + math.sin(ang) * rad * 0.4,
                                     p[2] + rng.uniform(-0.02, 0.16)),
                   d, rng.uniform(0.25, 0.55), rng,
                   rng.choice(PINE_COLS), facing=(0, 0, 1))
        # alpha pine bough sprays
        for j in range(5):
            nrm = V((rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8),
                     rng.uniform(0.5, 1.0))).normalized()
            size = rng.uniform(1.0, 1.8)
            foliage_card(kit, B["pine_card"],
                         (p[0] + rng.uniform(-0.3, 0.3),
                          p[1] + rng.uniform(-0.3, 0.3),
                          p[2] + rng.uniform(-0.08, 0.12)),
                         tuple(nrm), size, size * 0.8, rng, bend=0.12,
                         up_hint=(0, 0, 1), rot_limit=0.65)
    # a wide lower bough for the garden silhouette
    for j in range(3):
        a = rng.uniform(0, TAU)
        p = (x + math.cos(a) * rng.uniform(1.8, 3.0),
             y + math.sin(a) * rng.uniform(1.8, 3.0), g + h * 0.52)
        nrm = V((math.cos(a), math.sin(a), rng.uniform(0.1, 0.6))).normalized()
        foliage_card(kit, B["pine_card"], p, tuple(nrm),
                     rng.uniform(1.3, 1.9), rng.uniform(1.0, 1.5), rng,
                     bend=0.1, up_hint=(0, 0, 1), rot_limit=0.4)
    # moss at the base
    for k in range(3):
        kit.sphere(B["moss"], (x + rng.uniform(-1.4, 1.4),
                                y + rng.uniform(-1.4, 1.4), g + 0.04),
                   rng.uniform(0.35, 0.7), subdiv=2, scale=(1.2, 1.0, 0.14),
                   wobble=0.25, color=(0.11, 0.19, 0.065, 1.0), smooth=True)


# ---------------------------------------------------------------------------
# Bamboo
# ---------------------------------------------------------------------------

def bamboo_leaf(kit, B, pos, direction, rng, color, length=0.25, width=0.045):
    d = V(direction).normalized()
    up = V((0, 0, 1)) if abs(d.z) < 0.9 else V((1, 0, 0))
    side = d.cross(up).normalized()
    verts = [
        tuple(V(pos)),
        tuple(V(pos) + d * length * 0.45 + side * width),
        tuple(V(pos) + d * length),
        tuple(V(pos) + d * length * 0.45 - side * width),
    ]
    B.add(verts, [(0, 1, 2, 3)], uvs=[(0, 0), (1, 0), (1, 1), (0, 1)],
          cols=[color] * 4, smooth=True)


def bamboo_grove(kit, B, rect, seed=0, n_culms=32):
    rng = random.Random(seed)
    x0, y0, x1, y1 = rect
    placed = 0
    tries = 0
    culms = []
    while placed < n_culms and tries < n_culms * 50:
        tries += 1
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        if kit.pond_mask(x, y) > 0.05 or kit.zen_mask(x, y) > 0.12:
            continue
        if kit.dist_to_path(x, y) < 1.0 or math.hypot(x, y) < 9.0:
            continue
        g = kit.ground_height(x, y)
        hgt = rng.uniform(3.6, 6.8)
        lean = V((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0.0))
        nseg = 8
        pts = []
        for i in range(nseg + 1):
            t = i / nseg
            pts.append((x + lean.x * hgt * t ** 1.8 + math.sin(t * 5 + seed) * 0.06,
                        y + lean.y * hgt * t ** 1.8,
                        g + hgt * t))
        col = mixc((0.16, 0.30, 0.08, 1.0), (0.35, 0.55, 0.18, 1.0),
                   rng.random())
        r0 = rng.uniform(0.045, 0.075)
        tube_taper(kit, B["bamboo"], pts, r0, r0 * 0.55, sides=5, color=col)
        # node rings
        for ni in range(1, nseg):
            t = ni / nseg
            pz = g + hgt * t
            px = x + lean.x * hgt * t ** 1.8
            py = y + lean.y * hgt * t ** 1.8
            rr = r0 * (1 - 0.45 * t) * 1.22
            kit.tube(B["bamboo"], [(px, py, pz - 0.018), (px, py, pz + 0.018)],
                     [rr, rr], sides=5, color=(0.30, 0.42, 0.14, 1.0), cap=False,
                     smooth=True)
        # top branches and leaf clusters
        for bi in range(rng.randint(4, 7)):
            t = rng.uniform(0.62, 0.98)
            px = x + lean.x * hgt * t ** 1.8
            py = y + lean.y * hgt * t ** 1.8
            pz = g + hgt * t
            a = rng.uniform(0, TAU)
            d = (math.cos(a), math.sin(a), rng.uniform(0.1, 0.8))
            bpts = arc_points((px, py, pz), d, rng.uniform(0.5, 1.1), n=3,
                              bow=(0, 0, 0.18), wiggle=0.05, rng=rng)
            tube_taper(kit, B["bamboo"], bpts, 0.018, 0.008, sides=3,
                       color=(0.24, 0.40, 0.12, 1.0))
            tip = V(bpts[-1])
            if bi < 6:
                nrm = V((math.cos(a), math.sin(a), rng.uniform(0.4, 1.0))).normalized()
                foliage_card(kit, B["bamboo_card"], tuple(tip),
                             tuple(nrm), rng.uniform(1.3, 2.0),
                             rng.uniform(1.1, 1.7), rng, bend=0.08,
                             up_hint=(0, 0, 1), rot_limit=0.7)
            for li in range(rng.randint(4, 7)):
                aa = rng.uniform(0, TAU)
                dd = (math.cos(aa) * rng.uniform(0.5, 1.0),
                      math.sin(aa) * rng.uniform(0.5, 1.0),
                      rng.uniform(-0.8, 0.2))
                c = mixc((0.18, 0.36, 0.12, 1.0), (0.42, 0.62, 0.22, 1.0),
                         rng.random())
                bamboo_leaf(kit, B["bamboo"], tuple(tip + V(dd) * 0.12), dd,
                            rng, c, length=rng.uniform(0.18, 0.32),
                            width=rng.uniform(0.03, 0.05))
        placed += 1
        culms.append((x, y))
    # fallen bamboo leaves
    for i in range(int(placed * 5)):
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        if kit.pond_mask(x, y) > 0.05:
            continue
        z = kit.ground_height(x, y) + 0.02
        a = rng.uniform(0, TAU)
        bamboo_leaf(kit, B["bamboo"], (x, y, z),
                    (math.cos(a), math.sin(a), 0.0), rng,
                    (0.28, 0.34, 0.13, 1.0), length=0.22, width=0.035)


# ---------------------------------------------------------------------------
# Rocks, shoreline, waterfall, zen garden, paths
# ---------------------------------------------------------------------------

def rock_form(kit, B, x, y, r, seed, moss=0.6, flatten=0.62, sink=0.12,
              col=(0.22, 0.22, 0.20)):
    z = kit.ground_height(x, y)
    kit.rock(B["rock"], (x, y, z + r * 0.26), r, seed=seed,
             subdiv=3 if r > 0.7 else 2, flatten=flatten, moss=moss,
             sink=sink, stone_col=col)


def shoreline(kit, B):
    rng = random.Random(221)
    pts = kit.pond_outline(88)
    for i, (x, y) in enumerate(pts):
        if i % 2 == 1 and rng.random() < 0.55:
            continue
        r = rng.uniform(0.25, 0.85)
        dx = rng.uniform(-0.4, 1.4)
        xx = x + (x - kit.POND_C[0]) * 0.02 * dx
        yy = y + (y - kit.POND_C[1]) * 0.02 * dx
        rock_form(kit, B, xx, yy, r, seed=500 + i, moss=rng.uniform(0.45, 0.9),
                  flatten=rng.uniform(0.45, 0.7), sink=rng.uniform(0.05, 0.25),
                  col=(0.21, 0.21, 0.19))
    # big sculptural rocks at selected shore points
    for i, (a, r, sz) in enumerate([(0.2, 1.55, 1.2), (1.2, 1.7, 1.0),
                                    (2.3, 1.4, 1.35), (3.3, 1.6, 0.95),
                                    (4.6, 1.35, 1.1), (5.4, 1.5, 1.15)]):
        th = TAU * a / 6
        x = kit.POND_C[0] + math.cos(th) * (r + 9.2) * 1.05
        y = kit.POND_C[1] + math.sin(th) * (r + 9.2) * 0.85
        rock_form(kit, B, x, y, sz * 0.85, seed=700 + i, moss=0.8,
                  flatten=0.55, sink=0.15, col=(0.20, 0.20, 0.18))
    # waterfall: a mossy stone lip and side walls, with the cascade face open
    wx, wy = kit.LAYOUT["waterfall"]
    # back wall / shoulders (never place rocks in the falling-water channel)
    for i, (dx, dy, sz) in enumerate([
            (-2.2, 1.1, 1.55), (-1.3, 1.55, 1.35), (-0.2, 1.75, 1.85),
            (1.0, 1.5, 1.45), (2.1, 1.0, 1.35), (-2.9, 0.2, 1.0),
            (2.9, 0.2, 1.1), (-2.0, -0.3, 0.9), (2.1, -0.3, 0.95)]):
        g = kit.ground_height(wx + dx, wy + dy)
        kit.rock(B["rock"], (wx + dx, wy + dy, max(g, -0.4) + sz * 0.35),
                 sz, seed=800 + i, subdiv=3, flatten=0.72, moss=0.45,
                 sink=0.18, stone_col=(0.29, 0.295, 0.27))
    # flat stone lip at the top of the cascade
    gtop = kit.ground_height(wx, wy + 0.35)
    kit.rock(B["rock"], (wx, wy + 0.35, gtop + 0.75), 0.92, seed=870,
             subdiv=3, flatten=0.32, moss=0.3, sink=0.05,
             stone_col=(0.33, 0.33, 0.305))
    # a couple of rounded stepping stones at the base
    for i, (dx, dy, sz) in enumerate([(-1.0, -1.0, 0.55), (0.9, -0.9, 0.48)]):
        g = kit.ground_height(wx + dx, wy + dy)
        kit.rock(B["rock"], (wx + dx, wy + dy, max(g, kit.WATER_Z) + 0.16),
                 sz, seed=880 + i, subdiv=3, flatten=0.55, moss=0.7,
                 sink=0.12, stone_col=(0.27, 0.275, 0.25))
    # zen garden feature stones (2-3-2 composition)
    zen_rocks = [(17.2, 1.2, 0.62), (17.6, 3.0, 0.95), (21.4, 6.5, 1.15),
                 (24.2, 7.2, 0.6), (24.7, 2.0, 0.85), (20.4, 5.0, 0.45),
                 (22.8, 4.2, 0.34)]
    for i, (x, y, r) in enumerate(zen_rocks):
        z = 0.17
        kit.rock(B["rock"], (x, y, z + r * 0.38), r, seed=900 + i, subdiv=3,
                 flatten=0.82, moss=0.30, sink=0.18,
                 stone_col=(0.34, 0.34, 0.31))
        # moss island at the base, not over the whole stone
        kit.sphere(B["moss"], (x + r * 0.5, y - r * 0.35, 0.20),
                   r * 0.55, subdiv=2, scale=(1.2, 1.0, 0.10), wobble=0.3,
                   color=(0.10, 0.18, 0.06, 1.0), smooth=True)
    # scattered mossy stones
    for i in range(26):
        a = rng.uniform(0, TAU)
        r = rng.uniform(10.0, 41.0)
        x, y = math.cos(a) * r, math.sin(a) * r
        if not kit.land_ok(x, y, min_r=9.5, pond=True, zen=True, path_w=1.4):
            continue
        rock_form(kit, B, x, y, rng.uniform(0.16, 0.45), seed=950 + i,
                  moss=0.8, flatten=0.65, sink=0.05)


def zen_garden(kit, B):
    x0, y0, x1, y1 = kit.LAYOUT["zen"]
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    nx, ny = 38, 30
    verts, faces, uvs = [], [], []
    zbase = 0.155
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            u = i / nx
            x = x0 + (x1 - x0) * u
            y = y0 + (y1 - y0) * v
            # rounded, slightly organic edge
            ex = min(u, 1 - u)
            ey = min(v, 1 - v)
            edge = min(1.0, (ex * 8.0 + 0.04)) * min(1.0, (ey * 8.0 + 0.04))
            jitter_z = 0.012 * math.sin(u * 31 + v * 17) * math.sin(v * 19)
            verts.append((x, y, zbase + jitter_z * edge))
            uvs.append((u, v))   # unique UVs: raked texture reads at true scale
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = a + nx + 2
            d = a + nx + 1
            faces.append((a, b, c, d))
    B["gravel"].add(verts, faces, uvs=uvs,
                    cols=[(1, 1, 1, 1)] * len(verts), smooth=True)
    # low stone curb
    rng = random.Random(131)
    sides = [
        ((x0, y0), (x1, y0), "S"), ((x1, y0), (x1, y1), "E"),
        ((x1, y1), (x0, y1), "N"), ((x0, y1), (x0, y0), "W"),
    ]
    for (a, b, tag) in sides:
        ax, ay = a
        bx, by = b
        length = math.hypot(bx - ax, by - ay)
        n = max(4, int(length / 1.45))
        for i in range(n):
            if tag == "W" and 2 <= i <= 4:
                continue  # opening toward the pagoda
            t = (i + 0.5) / n
            x = ax + (bx - ax) * t
            y = ay + (by - ay) * t
            ang = math.atan2(by - ay, bx - ax)
            kit.box(B["stone"], (x, y, zbase + 0.01),
                    (length / n * 0.94, 0.34, 0.24),
                    rot=(0, 0, ang), chamfer=0.02, uv_scale=0.32)
    # dressed stones marking the corners
    for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        kit.box(B["stone"], (px, py, zbase + 0.02), (0.55, 0.55, 0.32),
                rot=(0, 0, 0.785), chamfer=0.03, uv_scale=0.32)
    # mossy islands in the gravel
    for (x, y, r) in [(18.3, 2.0, 0.55), (22.0, 6.0, 0.45), (24.8, 3.0, 0.4)]:
        kit.sphere(B["moss"], (x, y, zbase + 0.05), r, subdiv=2,
                   scale=(1.0, 1.0, 0.16), wobble=0.25,
                   color=(0.12, 0.20, 0.06, 1.0), smooth=True)


def stone_path(kit, B):
    rng = random.Random(313)
    pts = kit.path_points(46)
    for i, (x, y) in enumerate(pts):
        if i < 3 or y > -10.4:
            continue
        for k in (-1, 1):
            if rng.random() < 0.10:
                continue
            px = x + k * rng.uniform(0.30, 0.62) + rng.uniform(-0.12, 0.12)
            py = y + rng.uniform(-0.28, 0.28)
            rr = rng.uniform(0.24, 0.42)
            g = kit.ground_height(px, py)
            kit.rock(B["rock"], (px, py, g + 0.035), rr, seed=1200 + i * 3 + k,
                     subdiv=3, flatten=0.22, moss=0.45, sink=0.14,
                     stone_col=(0.185, 0.19, 0.17))
            # moss in the joints
            if rng.random() < 0.2:
                kit.sphere(B["moss"], (px + rng.uniform(-0.4, 0.4),
                                        py + rng.uniform(-0.2, 0.2),
                                        g + 0.035), rng.uniform(0.12, 0.25),
                           subdiv=1, scale=(1.2, 1.0, 0.10),
                           color=(0.11, 0.19, 0.06, 1.0), smooth=True)
    # flagstones at bridge ends
    for (bx, by) in kit.LAYOUT["bridge"]:
        for k in range(3):
            g = kit.ground_height(bx + k * 0.4, by + k * 0.2)
            kit.rock(B["rock"], (bx + k * 0.5, by + k * 0.25, g + 0.04),
                     0.45, seed=1400 + k, subdiv=3, flatten=0.25, moss=0.5,
                     sink=0.1, stone_col=(0.195, 0.20, 0.18))


# ---------------------------------------------------------------------------
# Undergrowth
# ---------------------------------------------------------------------------

def fern(kit, B, x, y, seed=0):
    rng = random.Random(seed)
    g = kit.ground_height(x, y)
    nfr = rng.randint(4, 7)
    for i in range(nfr):
        a = TAU * i / nfr + rng.uniform(-0.45, 0.45)
        p = V((x + math.cos(a) * 0.18, y + math.sin(a) * 0.18,
               g + 0.18))
        nrm = V((math.cos(a) * rng.uniform(0.6, 1.0),
                 math.sin(a) * rng.uniform(0.6, 1.0),
                 rng.uniform(0.3, 0.8))).normalized()
        size = rng.uniform(0.5, 0.9)
        foliage_card(kit, B["fern_card"], tuple(p), tuple(nrm),
                     size, size * 1.15, rng, bend=0.06,
                     up_hint=(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0),
                     rot_limit=0.5)


def grass_tuft(kit, B, x, y, seed=0):
    rng = random.Random(seed)
    g = kit.ground_height(x, y)
    nblade = rng.randint(7, 11)
    for i in range(nblade):
        a = rng.uniform(0, TAU)
        h = rng.uniform(0.22, 0.52)
        lean = rng.uniform(0.15, 0.55)
        pts = []
        for j in range(3):
            t = j / 2.0
            pts.append((x + math.cos(a) * lean * h * t * t,
                        y + math.sin(a) * lean * h * t * t,
                        g + h * t))
        w = rng.uniform(0.018, 0.035)
        col = mixc((0.16, 0.28, 0.09, 1.0), (0.36, 0.50, 0.17, 1.0),
                   rng.random())
        kit.ribbon(B["grass"], pts, [w, w * 0.7, 0.0], color=col,
                   uv_scale=0.5, facing=(math.cos(a + 1.57), math.sin(a + 1.57), 0.15))


def ground_details(kit, B):
    rng = random.Random(77)
    # emerald moss cushions tucked between the pond stones
    for i, (x, y) in enumerate(kit.pond_outline(72)[::2]):
        if kit.pond_mask(x, y) < 0.0 or (i % 3 == 0):
            continue
        dx = x - kit.POND_C[0]
        dy = y - kit.POND_C[1]
        L = math.hypot(dx, dy) + 1e-3
        px = x + dx / L * rng.uniform(-0.3, 0.4)
        py = y + dy / L * rng.uniform(-0.3, 0.4)
        g = kit.ground_height(px, py)
        kit.sphere(B["moss"], (px, py, max(g, kit.WATER_Z) + 0.02),
                   rng.uniform(0.16, 0.42), subdiv=2, scale=(1.0, 1.0, 0.11),
                   wobble=0.3, color=(0.10, 0.19, 0.055, 1.0), smooth=True)
    # ferns around shaded rocks and the pond
    fern_spots = [(15, 6, 1), (16.5, -0.4, 2), (26, 11, 3), (-30, -13, 4),
                  (-31, 7, 5), (-11, -22, 6), (-21, 10, 7), (9, 12, 8),
                  (12, -17, 9), (-12, 2, 10), (-25, 15, 11), (28, -3, 12),
                  (-6, -27, 13), (20, 14, 14), (-25.5, -3.0, 15),
                  (11.5, -14.5, 16), (-18.0, 13.8, 17), (23.5, 6.0, 18),
                  (-9.0, -30.0, 19), (2.0, 13.5, 20)]
    for (x, y, s) in fern_spots:
        fern(kit, B, x, y, seed=2000 + s)
    # grass tufts
    placed = 0
    tries = 0
    while placed < 330 and tries < 4200:
        tries += 1
        x = rng.uniform(-38, 38)
        y = rng.uniform(-40, 38)
        if not kit.land_ok(x, y, min_r=8.8, pond=True, zen=True, path_w=1.4):
            continue
        if kit.pond_mask(x, y) > 0.15:
            continue
        grass_tuft(kit, B, x, y, seed=3000 + placed)
        placed += 1
    # moss mounds around rocks, trees, plinth
    moss_spots = []
    for i in range(85):
        a = rng.uniform(0, TAU)
        r = rng.uniform(8.8, 40.0)
        x, y = math.cos(a) * r, math.sin(a) * r
        if kit.land_ok(x, y, min_r=8.8, pond=True, zen=True, path_w=1.6):
            moss_spots.append((x, y))
    for x, y in moss_spots:
        g = kit.ground_height(x, y)
        kit.sphere(B["moss"], (x, y, g + 0.03), rng.uniform(0.3, 0.8),
                   subdiv=2, scale=(1.0, 1.0, 0.13), wobble=0.25,
                   color=(0.10, 0.18, 0.055, 1.0), smooth=True)
    # small wildflowers - a few warm accents near the pond and path
    flower_spots = [(8.3, -14.0), (10.0, 8.0), (-5.0, -22.0), (-23.8, 15.6),
                    (14.2, 12.4), (-13.5, 8.0), (24.2, -16.0), (-18.2, -15.0)]
    for i, (x, y) in enumerate(flower_spots):
        g = kit.ground_height(x, y)
        for k in range(4):
            px = x + rng.uniform(-0.5, 0.5)
            py = y + rng.uniform(-0.5, 0.5)
            pz = kit.ground_height(px, py) + rng.uniform(0.12, 0.25)
            kit.tube(B["grass"], [(px, py, pz - 0.22), (px, py, pz)], 0.009,
                     sides=3, color=(0.22, 0.36, 0.12, 1.0), cap=False)
            for j in range(5):
                a = TAU * j / 5
                q = (px + math.cos(a) * 0.045, py + math.sin(a) * 0.045, pz + 0.02)
                kit.quad(B["blossom"], (px, py, pz + 0.02),
                         (q[0], q[1], q[2]),
                         (px + math.cos(a) * 0.10, py + math.sin(a) * 0.10, pz + 0.01),
                         (px + math.cos(a) * 0.05, py + math.sin(a) * 0.05, pz - 0.02),
                         color=(1.0, 0.86, 0.72, 1.0), smooth=False)
    # clipped shrubs near the pagoda and path
    shrubs = [(9.4, 5.8), (-10.8, 3.0), (-9.8, -4.6), (10.0, -7.8),
              (12.8, -10.5), (-12.8, -12.0)]
    for i, (x, y) in enumerate(shrubs):
        g = kit.ground_height(x, y)
        for k in range(3):
            kit.sphere(B["moss"], (x + rng.uniform(-0.6, 0.6),
                                    y + rng.uniform(-0.6, 0.6), g + 0.22),
                       rng.uniform(0.45, 0.8), subdiv=2, scale=(1.0, 1.0, 0.57),
                       wobble=0.28, color=(0.11, 0.20, 0.065, 1.0), smooth=True)
        if i % 2 == 0:
            for k in range(8):
                kit.sphere(B["blossom"], (x + rng.uniform(-0.6, 0.6),
                                           y + rng.uniform(-0.6, 0.6),
                                           g + rng.uniform(0.45, 0.8)),
                           0.045, subdiv=1, color=(1.0, 0.72, 0.68, 1.0),
                           smooth=True)


def fallen_petals(kit, B):
    rng = random.Random(55)
    cherry = kit.LAYOUT["cherry"]
    cols = [(1.0, 0.72, 0.78, 1.0), (0.98, 0.60, 0.68, 1.0),
            (1.0, 0.83, 0.85, 1.0), (0.92, 0.52, 0.60, 1.0)]
    for ci, (x, y) in enumerate(cherry[:5]):
        for i in range(105):
            a = rng.uniform(0, TAU)
            r = math.sqrt(rng.uniform(0, 28))
            px = x + math.cos(a) * r
            py = y + math.sin(a) * r
            if kit.pond_mask(px, py) > 0.05 or kit.zen_mask(px, py) > 0.3:
                continue
            z = kit.ground_height(px, py) + 0.012
            kit.petal(B["petal"], (px, py, z), rng.uniform(0.022, 0.045),
                      (rng.uniform(0, 6), rng.uniform(0, 6), 0), rng.choice(cols))
            if rng.random() < 0.18:
                # tiny fallen petals grouped in a drift
                for k in range(3):
                    kit.petal(B["petal"], (px + rng.uniform(-0.2, 0.2),
                                           py + rng.uniform(-0.2, 0.2), z + 0.005),
                              rng.uniform(0.015, 0.03),
                              (rng.random(), rng.random(), 0), rng.choice(cols))
    # fallen maple leaves, a warm counterpoint under the maples
    for (x, y) in kit.LAYOUT["maple"][:4]:
        for i in range(45):
            a = rng.uniform(0, TAU)
            r = math.sqrt(rng.uniform(0, 18))
            px = x + math.cos(a) * r
            py = y + math.sin(a) * r
            if kit.pond_mask(px, py) > 0.05:
                continue
            z = kit.ground_height(px, py) + 0.012
            kit.petal(B["petal"], (px, py, z), rng.uniform(0.045, 0.075),
                      (rng.random(), rng.random(), 0), (0.52, 0.08, 0.035, 1.0))


def pond_life(kit, B):
    rng = random.Random(19)
    cent = kit.POND_C
    placed = 0
    while placed < 34:
        a = rng.uniform(0, TAU)
        r = rng.uniform(1.8, 6.5)
        x = cent[0] + math.cos(a) * r * 1.15
        y = cent[1] + math.sin(a) * r * 0.9
        if kit.pond_mask(x, y) < 0.4:
            continue
        z = kit.WATER_Z + 0.008
        rr = rng.uniform(0.10, 0.20)
        col = mixc((0.10, 0.22, 0.07, 1.0), (0.22, 0.38, 0.14, 1.0), rng.random())
        kit.disc(B["lily"], (x, y, z), rr, sides=17, color=col, smooth=True,
                 radius_fn=lambda a, rr=rr: rr * (0.90 + 0.10 * math.cos(a * 3)))
        if rng.random() < 0.3:
            for k in range(2):
                kit.quad(B["lily"], (x - 0.03, y - 0.03, z + 0.025),
                         (x + 0.03, y - 0.03, z + 0.025),
                         (x, y, z + 0.05), (x + 0.02, y + 0.02, z + 0.04),
                         color=(1.0, 0.82, 0.86, 1.0), smooth=False)
        placed += 1
    # lotus flowers
    for i, (x, y) in enumerate([(-20.8, 1.4), (-16.0, -6.2), (-21.5, -8.0)]):
        z = kit.WATER_Z + 0.04
        for j in range(8):
            a = TAU * j / 8
            dx, dy = math.cos(a) * 0.12, math.sin(a) * 0.12
            kit.quad(B["lily"], (x, y, z + 0.03),
                     (x + dx * 0.6, y + dy * 0.6, z + 0.14),
                     (x + dx, y + dy, z + 0.09),
                     (x + dx * 0.5, y + dy * 0.5, z),
                     color=(1.0, 0.66, 0.72, 1.0), smooth=False)
        kit.sphere(B["gold"], (x, y, z + 0.12), 0.045, subdiv=1,
                   color=(0.95, 0.75, 0.25, 1.0), smooth=True)


# ---------------------------------------------------------------------------
# Distant forest, mountains, cedars
# ---------------------------------------------------------------------------

def distant_tree(kit, B, x, y, g, h, rng, hazy=True, near=False):
    """Layered, soft-crowned distant tree: rounded masses rather than a cone."""
    if hazy:
        c_lo = (0.040, 0.070, 0.062, 1.0)
        c_hi = (0.085, 0.125, 0.115, 1.0)
    else:
        c_lo = (0.028, 0.058, 0.038, 1.0)
        c_hi = (0.065, 0.120, 0.080, 1.0)
    # trunk
    tube_taper(kit, B["distant"],
               [(x, y, g), (x, y, g + h * 0.35)],
               h * 0.020, h * 0.010, sides=4, color=c_lo)
    # layered crown, slightly leaning
    tiers = 7 if near else 5
    lean = V((rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), 0.0))
    for t in range(tiers):
        u = t / max(1, tiers - 1)
        zz = g + h * (0.20 + 0.74 * u)
        rr = h * (0.175 - 0.120 * u) * rng.uniform(0.86, 1.10)
        if near:
            rr *= 0.62  # slender cypress framing the pagoda
        p = (x + lean.x * h * u + rng.uniform(-0.16, 0.16) * h * 0.05,
             y + lean.y * h * u + rng.uniform(-0.16, 0.16) * h * 0.05, zz)
        cc = mixc(c_lo, c_hi, u * 0.7 + rng.uniform(-0.08, 0.08))
        kit.sphere(B["distant"], p, rr, subdiv=1, scale=(1.15, 1.05, 0.62),
                   wobble=0.35, seed=int(x * 3 + y * 5 + t * 7),
                   color=cc, smooth=True)
        if t % 2 and not near:
            # a little side bough breaks the lollipop silhouette
            ang = rng.uniform(0, TAU)
            kit.sphere(B["distant"],
                       (p[0] + math.cos(ang) * rr * 0.9,
                        p[1] + math.sin(ang) * rr * 0.9,
                        p[2] - rr * 0.12),
                       rr * rng.uniform(0.45, 0.7), subdiv=1,
                       scale=(1.25, 0.9, 0.55), wobble=0.3,
                       color=cc, smooth=True)
    # dark forest floor shadow
    kit.sphere(B["distant"], (x, y, g + 0.25), h * 0.13, subdiv=1,
               scale=(1.45, 1.1, 0.18), wobble=0.3,
               color=(0.035, 0.055, 0.045, 1.0), smooth=True)


def distant_landscape(kit, B):
    # A few very distant, low hill masses give the horizon depth without
    # competing with the pagoda or blocking any sunlight (this batch never
    # casts shadows and is hidden from diffuse/glossy light paths).
    hills = [
        (-52.0, 186.0, 86.0, 38.0, 17.0),
        (78.0, 201.0, 105.0, 44.0, 20.0),
        (-176.0, 96.0, 92.0, 48.0, 15.0),
        (164.0, -88.0, 120.0, 55.0, 13.0),
    ]
    for i, (hx, hy, rx, ry, hz) in enumerate(hills):
        c = (0.085 + 0.012 * i, 0.115 + 0.012 * i, 0.115 + 0.010 * i, 1.0)
        kit.sphere(B["distant"], (hx, hy, -hz * 0.28), hz,
                   subdiv=3, scale=(rx / hz, ry / hz, 1.05),
                   wobble=0.10, seed=71 + i, color=c, smooth=True)
        # second, lower shoulder for an organic ridge
        kit.sphere(B["distant"], (hx + rx * 0.55, hy - ry * 0.25, -hz * 0.34),
                   hz * 0.68, subdiv=3,
                   scale=(rx / hz * 0.55, ry / hz * 0.9, 1.0),
                   wobble=0.12, seed=81 + i,
                   color=(0.075 + 0.01 * i, 0.10 + 0.01 * i, 0.11 + 0.01 * i, 1.0),
                   smooth=True)
    return None

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

BATCHES = ("bark", "blossom", "maple", "pine", "bamboo", "grass", "fern",
           "moss", "rock", "distant", "petal", "lily", "gold", "stone",
           "gravel", "blossom_card", "maple_card", "pine_card", "bamboo_card",
           "fern_card", "cedar_card")


def build(kit):
    global kit_ref
    kit_ref = kit
    B = {name: kit.batch(name) for name in BATCHES}
    before_v = sum(b.nv for b in B.values())
    before_t = sum(b.tris for b in B.values())

    # trees -----------------------------------------------------------------
    for i, (x, y) in enumerate(kit.LAYOUT["cherry"][:4]):
        cherry_tree(kit, B, x, y, seed=10 + i * 31)
    for i, (x, y) in enumerate(kit.LAYOUT["maple"][:4]):
        maple_tree(kit, B, x, y, seed=100 + i * 37)
    for i, (x, y) in enumerate(kit.LAYOUT["pine"][:4]):
        pine_tree(kit, B, x, y, seed=200 + i * 41)
    for i, rect in enumerate(kit.LAYOUT["bamboo"]):
        bamboo_grove(kit, B, rect, seed=300 + i * 53,
                     n_culms=[34, 30, 34, 26][i])

    # hard landscape -------------------------------------------------------
    zen_garden(kit, B)
    shoreline(kit, B)
    stone_path(kit, B)
    ground_details(kit, B)
    fallen_petals(kit, B)
    pond_life(kit, B)
    distant_landscape(kit, B)

    dv = sum(b.nv for b in B.values()) - before_v
    dt = sum(b.tris for b in B.values()) - before_t
    print(f"[nature] added {dv:,} verts / {dt:,} tris")
    return None
