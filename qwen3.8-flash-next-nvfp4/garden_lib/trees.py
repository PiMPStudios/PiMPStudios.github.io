"""Vegetation: the five signature Japanese garden plants plus ground cover.

Form first - a Japanese garden is identified by *how the trees grow* as much as
by what is planted.  So each species gets an honest branching model:

  sakura   short trunk, branches that climb steeply then flatten into an
           umbrella crown (Somei-yoshino habit), pink petal cards
  momiji   multi-stemmed maple, low forks, rounded loose crown
  matsu    black pine: knarled leaning trunk, branches in whorls, each ending
           in a flat pruned "pad" of needles
  take     bamboo culms straight out of a clump, leaf mass in the upper third
  tsutsuji clipped shrub spheres along the paths

Everything above the trunk is crossed alpha cards, one mesh per tree, and each
tree is built once as a prototype then placed with linked duplicates so the GLB
carries them as instances instead of a million unique triangles.
"""
import math
import numpy as np

import bpy

from . import geo, layout as LY
from .noise import TAU, fbm, smoothstep

BBOX_GARDEN = (-50.0, -50.0, 50.0, 50.0)
THIN = 0.60          # real branches read thinner than their structural radius
# (centre x, centre y, clump width, clump depth) - bamboo against the edges
BAMBOO_SPOTS = [(-46.0, 26.0, 10.0, 7.0), (40.0, 21.0, 6.0, 5.0), (-43.0, -18.0, 5.5, 4.5),
                (34.0, 27.0, 5.0, 4.0), (-30.0, 33.0, 6.0, 4.0), (46.0, -12.0, 5.0, 4.5)]

# ---------------------------------------------------------------- branching
def _cone_dir(rng, d, phi, up=0.0):
    """A direction at angle phi from d, rotated about a random azimuth."""
    d = np.asarray(d, dtype=np.float64)
    d = d / max(1e-9, np.linalg.norm(d))
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ref)
    u /= max(1e-9, np.linalg.norm(u))
    v = np.cross(d, u)
    az = rng.uniform(0, TAU)
    nd = d * math.cos(phi) + (u * math.cos(az) + v * math.sin(az)) * math.sin(phi)
    nd[2] += up
    return nd / max(1e-9, np.linalg.norm(nd))


def _grow(rng, origin, direction, length, radius, depth, items, tips, spread=0.55,
          droop=0.30, segs=5, lenfac=0.68, radfac=0.60, tip_depth=None, node=0,
          fpts=None):
    """Recursive branch generator.

    Appends (path, r0, r1) tube specs to items, and - for terminal twigs - points
    along the twig to fpts, so foliage rides the whole end of a branch instead of
    only its tip.  That is the difference between a tree and a broom.
    """
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(1e-9, np.linalg.norm(d))
    P = [np.asarray(origin, dtype=np.float64)]
    for i in range(segs):
        step = length / segs
        wobble = rng.normal(0.0, spread / max(1, segs) * 1.8, 3)
        wobble[2] = 0.0
        d = d + wobble
        d[2] -= droop * (0.55 if node else 1.0) / segs
        # gravity is a suggestion: limbs arch, they do not spear the ground
        zfloor = -0.30 if depth <= 0 else (-0.10 if depth == 1 else 0.04)
        if d[2] < zfloor:
            d[2] = zfloor
        d = d / max(1e-9, np.linalg.norm(d))
        P.append(P[-1] + d * step)
    P = np.array(P)
    items.append((P, radius * THIN, radius * radfac * THIN))
    if depth <= 0:
        tips.append(P[-1].copy())
        if fpts is not None:
            for i in range(1, len(P)):
                fpts.append(P[i].copy())
                fpts.append((P[i] + P[i - 1]) * 0.5)
        return P
    nch = 2 + int(rng.integers(0, 2))
    for k in range(nch):
        idx = int(np.clip(rng.integers(1, segs + 1), 1, segs - 1)) if segs > 2 else 1
        base = P[idx]
        pd = P[idx] - P[max(0, idx - 1)]
        pd = pd / max(1e-9, np.linalg.norm(pd))
        phi = rng.uniform(0.42, 0.95) if node == 0 else rng.uniform(0.50, 1.15)
        nd = _cone_dir(rng, pd, phi, up=0.30 if node == 0 else 0.06)
        nd += rng.normal(0.0, 0.10, 3)
        _grow(rng, base, nd, length * lenfac * rng.uniform(0.78, 1.18),
              radius * radfac, depth - 1, items, tips, spread * 1.12, droop * 1.15,
              max(3, segs - 1), lenfac, radfac, tip_depth, node + 1, fpts)
    if len(P) > 2:
        tips.append(P[-1].copy())
    return P


def _ellipsoid_cloud(rng, centre, radii, n, shell=0.72):
    """Points inside a squashed ellipsoid, biased towards the shell."""
    v = rng.normal(0, 1, (n, 3))
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    r = shell + (1.0 - shell) * rng.uniform(0, 1, (n, 1)) ** 0.6
    return np.asarray(centre)[None, :] * 1.0 + v * r * np.asarray(radii)[None, :]


def _crown_dome(rng, centre, rx, rz, n, flat=0.55):
    """Anchors on a flattened dome - the umbrella crown of a cherry."""
    a = rng.uniform(0, TAU, n)
    u = rng.uniform(0.0, 1.0, n)
    r = np.sqrt(u)
    x = centre[0] + rx * r * np.cos(a)
    y = centre[1] + rx * r * np.sin(a)
    z = centre[2] + rz * np.cos(np.clip(r, 0, 1) * math.pi * 0.5) * (1.0 - flat * 0.35)
    z -= rz * 0.42 * r ** 2
    return np.stack([x, y, z], 1)


# ------------------------------------------------------------------ species
def sakura(rng, seed=0, height=None):
    """Prunus x yedoensis: climbing branches flattening into a broad dome."""
    h = height or rng.uniform(7.6, 11.4)
    items = []
    tips = []
    fpts = []
    lean = rng.normal(0, 0.10, 2)
    _grow(rng, (0, 0, 0), (lean[0], lean[1], 1.0), h * 0.40, 0.30, 1, items, tips,
          spread=0.30, droop=-0.30, segs=4, lenfac=0.92, radfac=0.66, fpts=fpts)
    # main limbs: steep climb, then outward and slightly down, staggered up the trunk
    nlimb = int(rng.integers(4, 8))
    crown_c = np.array([lean[0] * h * 0.5, lean[1] * h * 0.5, h * 0.52])
    for i in range(nlimb):
        a = i / nlimb * TAU + rng.uniform(-0.3, 0.3)
        up = rng.uniform(0.80, 1.45)
        d = np.array([math.cos(a) * 0.62, math.sin(a) * 0.62, up])
        zz = h * (0.42 + 0.16 * rng.uniform(0, 1))
        base = np.array([crown_c[0], crown_c[1], zz]) + \
            np.array([math.cos(a), math.sin(a), 0.0]) * 0.30
        _grow(rng, base, d, h * rng.uniform(0.22, 0.33), 0.165, 3, items, tips,
              spread=0.62, droop=0.42, segs=5, lenfac=0.70, radfac=0.56, fpts=fpts)
    trunk = _tag(geo.multi_tube('sakura_trunk', items, segs=7, mat=None,
                                uv_scale=0.75), 'bark_cherry')
    rx = h * rng.uniform(0.52, 0.66)
    anchors = np.array(fpts) if fpts else np.array(tips)
    extra = _crown_dome(rng, (crown_c[0], crown_c[1], h * rng.uniform(0.60, 0.72)),
                        rx, h * 0.30, int(230 * (h / 9.0) ** 2), flat=0.5)
    anchors = np.vstack([anchors, extra])
    canopy = _tag(geo.cards('sakura_leaf', anchors, rng.uniform(0.50, 0.66), cross=3,
                            tilt=0.60, seed=seed + 11, hrel=(0.9, 1.4), base_drop=0.44),
                  'petal')
    return [trunk, canopy], h


def maple(rng, seed=0, height=None):
    """Acer palmatum: several stems from a low fork, loose rounded crown."""
    h = height or rng.uniform(5.2, 8.4)
    items = []
    tips = []
    fpts = []
    nstem = int(rng.integers(2, 5))
    for i in range(nstem):
        a = i / nstem * TAU + rng.uniform(-0.4, 0.4)
        splay = rng.uniform(0.14, 0.34)
        _grow(rng, (rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), 0.0),
              (math.cos(a) * splay, math.sin(a) * splay, 1.0),
              h * rng.uniform(0.42, 0.56), 0.155 * (1.15 if nstem == 1 else 0.85),
              3, items, tips, spread=0.52, droop=0.20, segs=5, lenfac=0.72, radfac=0.58,
              fpts=fpts)
    trunk = _tag(geo.multi_tube('maple_trunk', items, segs=7, mat=None,
                                uv_scale=0.8), 'bark_maple')
    anchors = np.array(fpts) if fpts else np.array(tips)
    extra = _ellipsoid_cloud(rng, (0, 0, h * 0.78),
                             (h * 0.46, h * 0.46, h * 0.30),
                             int(210 * (h / 6.5) ** 2), shell=0.62)
    anchors = np.vstack([anchors, extra])
    canopy = _tag(geo.cards('maple_leaf', anchors, rng.uniform(0.44, 0.60), cross=3,
                            tilt=0.66, seed=seed + 23, hrel=(0.95, 1.45), base_drop=0.46),
                  'leaf_maple')
    return [trunk, canopy], h


def _pine_pad(rng, centre, radius, thick, mat, name, seed=0):
    """One pruned needle pad: cards stacked in a shallow horizontal disc."""
    n = max(9, int(radius * radius * 19))
    a = rng.uniform(0, TAU, n)
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    x = centre[0] + r * np.cos(a)
    y = centre[1] + r * np.sin(a)
    z = centre[2] + rng.normal(0, thick, n) + 0.10 * r / max(0.4, radius)
    anchors = np.stack([x, y, z], 1)
    return geo.cards(name, anchors, rng.uniform(0.58, 0.82), cross=2, tilt=0.22,
                     seed=seed, hrel=(0.60, 1.00), base_drop=0.30)


def pine(rng, seed=0, height=None):
    """Pinus thunbergii as a pruned garden pine: lean, whorls, flat pads."""
    h = height or rng.uniform(4.6, 8.2)
    items = []
    pads = []
    # trunk: strong character curve, ending in a drooping leader
    lean = rng.uniform(-0.42, 0.42)
    n = 9
    z = np.linspace(0, h, n)
    sway = np.sin(np.linspace(0, rng.uniform(1.1, 2.0) * math.pi, n)) * rng.uniform(0.35, 0.95)
    xs = sway * math.cos(lean) + z * math.sin(lean) * 0.22
    ys = sway * math.sin(lean) * 0.6
    pts = np.stack([xs, ys, z], 1)
    rad = np.linspace(0.30, 0.075, n) * rng.uniform(0.85, 1.2)
    items.append((pts, rad, rad))
    # branch whorls rising up the trunk, pads getting smaller with height
    nwhorl = int(rng.integers(4, 7))
    for i in range(nwhorl):
        t = (i + rng.uniform(0.15, 0.6)) / nwhorl
        idx = int(np.clip(t * (n - 1), 1, n - 2))
        base = pts[idx]
        nb = int(rng.integers(2, 4))
        a0 = rng.uniform(0, TAU)
        for k in range(nb):
            a = a0 + k / nb * TAU + rng.uniform(-0.3, 0.3)
            dropang = rng.uniform(0.16, 0.42)
            L = (h - base[2]) * rng.uniform(0.42, 0.72) + 1.0
            d = np.array([math.cos(a), math.sin(a), -dropang])
            blist = []
            btips = []
            _grow(rng, base, d, L, 0.105, 1, blist, btips, spread=0.22, droop=0.16,
                  segs=4, lenfac=0.7, radfac=0.55)
            items += blist
            endp = max(blist, key=lambda it: len(it[0]))[0][-1]
            pr = max(0.85, (h - endp[2]) * rng.uniform(0.30, 0.46) + 0.55)
            pads.append((endp, pr))
    top = pts[-1]
    pads.append((top + np.array([0, 0, -0.15]), max(1.0, h * 0.26)))
    trunk = _tag(geo.multi_tube('pine_trunk', items, segs=7, mat=None,
                                uv_scale=0.9), 'bark_pine')
    cards_objs = []
    for i, (c, r) in enumerate(pads):
        cards_objs.append(_tag(_pine_pad(rng, c, r, 0.20, None, 'pine_pad%d' % i,
                                          seed=seed + i), 'leaf_pine'))
    return [trunk] + cards_objs, h


def bamboo_clump(rng, seed=0, width=6.0, depth=4.0, height=7.0, nculm=None):
    """A clump of timber bamboo: culms straight up, leaf mass in the top third."""
    n = nculm or int(width * depth * rng.uniform(1.1, 1.6))
    items = []
    leafanchors = []
    for i in range(n):
        a = rng.uniform(0, TAU)
        rr = math.sqrt(rng.uniform(0, 1))
        x = math.cos(a) * rr * width * 0.5
        y = math.sin(a) * rr * depth * 0.5
        hh = height * rng.uniform(0.62, 1.12) * (1.0 - 0.32 * rr)
        bend = rng.uniform(0.25, 1.5)
        dirn = rng.uniform(0, TAU)
        m = 8
        t = np.linspace(0, 1, m)
        px = x + t * t * bend * math.cos(dirn)
        py = y + t * t * bend * math.sin(dirn)
        pts = np.stack([px, py, t * hh], 1)
        r0 = rng.uniform(0.030, 0.062)
        rad = r0 * (1.0 - 0.42 * t)
        items.append((pts, rad, rad))
        # leafy twig fans from the upper half
        ntw = int(rng.integers(3, 6))
        for k in range(ntw):
            tt = rng.uniform(0.42, 0.98)
            idx = int(np.clip(tt * (m - 1), 1, m - 1))
            base = pts[idx]
            aa = rng.uniform(0, TAU)
            out = rng.uniform(0.5, 1.5)
            tip = base + np.array([math.cos(aa) * out, math.sin(aa) * out,
                                   rng.uniform(-0.35, 0.55)])
            mid = (base + tip) * 0.5 + np.array([0, 0, 0.22])
            leafanchors += list(np.linspace(mid, tip, 4))
            items.append((np.stack([base, mid, tip], 1), np.array([0.020, 0.014, 0.007]),
                          0.007))
    culms = _tag(geo.multi_tube('bamboo_culm', items, segs=6, mat=None, uv_scale=1.0,
                                cap_base=False), 'bamboo')
    anchors = np.array(leafanchors)
    leaves = _tag(geo.cards('bamboo_leaf', anchors, rng.uniform(0.44, 0.62), cross=3,
                            tilt=0.95, seed=seed + 5, hrel=(1.2, 2.1), base_drop=0.52),
                  'leaf_bamboo')
    return [culms, leaves], height


# ------------------------------------------------------------- small plants
def shrub(rng, seed=0, r=None):
    """Tsutsuji: a clipped sphere on a short trunk."""
    r = r or rng.uniform(0.62, 1.35)
    items = [((np.array([[0, 0, 0], [rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), r * 0.8]]),
               r * 0.11, r * 0.08))]
    trunk = _tag(geo.multi_tube('shrub_trunk', items, segs=6, mat=None,
                                uv_scale=1.0), 'bark_maple')
    c = (0, 0, r * 0.8 + r * 0.72)
    anchors = _ellipsoid_cloud(rng, c, (r * 0.95, r * 0.95, r * 0.88),
                               int(72 * (r / 0.9) ** 2), shell=0.82)
    canopy = _tag(geo.cards('shrub_leaf', anchors, r * rng.uniform(0.38, 0.52), cross=3,
                            tilt=0.55, seed=seed + 31, hrel=(0.9, 1.3), base_drop=0.47),
                  'leaf_broad')
    return [trunk, canopy], r


def fern(rng, seed=0, size=None):
    """Ground fern: a few upright, outward-leaning frond cards."""
    s = size or rng.uniform(0.34, 0.62)
    n = int(rng.integers(6, 11))
    a = np.linspace(0, TAU, n, endpoint=False) + rng.uniform(0, TAU)
    anchors = np.stack([np.cos(a) * s * 0.42, np.sin(a) * s * 0.42,
                        np.full(n, s * 0.55)], 1)
    return [_tag(geo.cards('fern_card', anchors, s * rng.uniform(1.15, 1.5), cross=1,
                           tilt=0.42, seed=seed + 41, hrel=(1.5, 2.3), base_drop=0.52),
                 'fern')], s


def tuft(rng, seed=0, size=None, cross=2):
    """Grass / sedge tuft: cards fanning out from one base point."""
    s = size or rng.uniform(0.30, 0.58)
    n = int(rng.integers(3, 5))
    anchors = np.array([[0, 0, s * 0.5]])
    return [_tag(geo.cards('grass_card', anchors, s * rng.uniform(0.95, 1.35),
                           cross=cross * 2, tilt=0.30, seed=seed + 53, hrel=(1.6, 2.7),
                           base_drop=0.52), 'grass')], s


def moss_mound(rng, seed=0, r=None):
    """Low moss hummock - solid, so it reads as soft ground relief."""
    r = r or rng.uniform(0.34, 0.86)
    ob = _tag(geo.sphere('moss_mound', r=r, segs=14, rings=5, scale=(1.0, 0.95, 0.21),
                         cz=r * 0.02), 'moss')
    geo.noise_displace(ob, amp=r * 0.10, scale=1.7 / r, seed=seed)
    geo.smooth_all(ob)
    return [ob], r


def iris_bed(rng, seed=0, w=None):
    """Hana-shobu at the water's edge: broad leaves plus a few flower spikes."""
    w = w or rng.uniform(0.5, 0.85)
    n = int(rng.integers(7, 12))
    a = rng.uniform(0, TAU, n)
    rr = w * np.sqrt(rng.uniform(0, 1, n))
    anchors = np.stack([rr * np.cos(a), rr * np.sin(a), np.full(n, w * 0.55)], 1)
    leaves = _tag(geo.cards('iris_leaf', anchors, w * rng.uniform(1.05, 1.4), cross=2,
                            tilt=0.24, seed=seed + 61, hrel=(1.8, 2.9), base_drop=0.52),
                  'leaf_broad')
    return [leaves], w


# --------------------------------------------------------------- placement
def _tag(ob, matname):
    ob['matname'] = matname
    return ob


def _prototypes(builder, nvar, seed, **kw):
    """Build nvar distinct variants of a species; returns [(objects, height)]."""
    out = []
    for i in range(nvar):
        r = np.random.default_rng(seed * 7919 + i * 131)
        parts, h = builder(r, seed=seed * 977 + i, **kw)
        out.append((parts, h))
    return out


def _join_proto(parts, name, M, pi):
    """Merge a prototype's parts per material into as few objects as possible."""
    groups = {}
    for p in parts:
        groups.setdefault(p.get('matname', 'wood'), []).append(p)
    objs = []
    for mname, lst in groups.items():
        j = geo.join(lst, '%s_p%d_%s' % (name, pi, mname))
        if j is None:
            continue
        geo.set_material(j, M[mname])
        objs.append(j)
    return objs


def place(M, coll, protos, spots, name, sink=0.10, scale_jit=(0.90, 1.12),
          zoff=-0.02, lean=0.0, rng=None):
    """Put prototypes down at spots as linked duplicates (real GLB instances)."""
    rng = rng or np.random.default_rng(1234)
    prows = []
    scratch = []
    for pi, (parts, h) in enumerate(protos):
        objs = _join_proto(parts, name, M, pi)
        for o in objs:
            scratch.append(o)
        prows.append((objs, h))
    if not prows:
        return 0
    placed = 0
    for spot in spots:
        x, y = float(spot[0]), float(spot[1])
        pi = int(spot[2]) if len(spot) > 2 and spot[2] is not None else \
            int(rng.integers(0, len(prows)))
        pi = min(pi, len(prows) - 1)
        objs, h = prows[pi]
        sc = rng.uniform(*scale_jit)
        scz = sc * rng.uniform(0.93, 1.09)
        rot = (rng.uniform(-lean, lean), rng.uniform(-lean, lean), rng.uniform(0, TAU))
        z = LY.ground_h(x, y) + zoff - sink * 0.0
        for o in objs:
            d = geo.dup(o, loc=(x, y, z), rot=rot, scale=(sc, sc, scz), coll=coll)
            d.name = '%s_%04d' % (name, placed)
        placed += 1
    for o in scratch:
        bpy_remove(o)
    return placed


def bpy_remove(ob):
    import bpy
    me = ob.data
    if ob.name in bpy.data.objects:
        bpy.data.objects.remove(ob, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


# --------------------------------------------------------- garden assembly
def build(M, coll):
    """All planting: signature trees, bamboo, shrubs, ground cover, moss."""
    import time
    rng = np.random.default_rng(4242)
    stats = {}

    def _t(msg):
        print('   [%6.1fs] %s' % (time.time() - _T0, msg), flush=True)

    # ---- cherry: the stars of the spring garden
    _T0 = time.time()
    spots = [(x, y, None) for (x, y) in LY.CHERRY_SPOTS]
    protos = _prototypes(sakura, 5, 11)
    stats['sakura'] = place(M, coll, protos, spots, 'tree_sakura', sink=0.25, rng=rng)
    _t('sakura %d' % stats['sakura'])
    # ---- maple, incl. extra ones tucked against rocks and the stream
    mx = list(LY.MAPLE_SPOTS)
    mx += [(-24.5 + rng.uniform(-3, 3), -21.0 + rng.uniform(-3, 3)) for _ in range(5)]
    mx += [(rng.uniform(-40, -30), rng.uniform(-24, -18)) for _ in range(4)]
    protos = _prototypes(maple, 5, 23)
    stats['momiji'] = place(M, coll, protos, [(x, y, None) for (x, y) in mx],
                            'tree_maple', sink=0.20, rng=rng)
    _t('momiji %d' % stats['momiji'])
    # ---- pine: the ones that decide whether a garden looks Japanese
    protos = _prototypes(pine, 5, 37)
    stats['matsu'] = place(M, coll, protos, [(x, y, None) for (x, y) in LY.PINE_SPOTS],
                           'tree_pine', sink=0.30, rng=rng)
    _t('matsu %d' % stats['matsu'])
    # ---- bamboo clumps along the edges and behind the fence lines
    bspots = []
    for (bx, by, w, d) in BAMBOO_SPOTS:
        for i in range(int(rng.uniform(2, 4))):
            bspots.append((bx + rng.uniform(-w * 0.34, w * 0.34),
                           by + rng.uniform(-d * 0.34, d * 0.34), None))
    protos = _prototypes(bamboo_clump, 4, 53, width=5.2, depth=3.6, height=7.4)
    stats['take'] = place(M, coll, protos, bspots, 'bamboo', sink=0.16,
                          scale_jit=(0.82, 1.16), rng=rng)
    _t('take %d' % stats['take'])
    # ---- clipped shrubs along the paths
    sp = _along_paths(offset=(2.0, 4.2), n=64, seed=71, min_slope=0.42)
    protos = _prototypes(shrub, 5, 61)
    stats['shrub'] = place(M, coll, protos, sp, 'shrub', sink=0.08,
                           scale_jit=(0.80, 1.25), rng=rng)
    _t('shrub %d' % stats['shrub'])
    # ---- moss mounds: the soft carpet between rocks and trees
    mp = _field(150, 0.42, 83, clump=0.115, water=0.6, pad=1.5, path=1.6)
    protos = _prototypes(moss_mound, 3, 73)
    stats['moss'] = place(M, coll, protos, mp, 'moss_mound', sink=0.14,
                          scale_jit=(0.75, 1.30), rng=rng)
    _t('moss %d' % stats['moss'])
    # ---- ferns in the shade of the pines and maples
    fp = _field(300, 0.35, 89, clump=0.10, water=0.4, pad=1.2, path=1.1)
    protos = _prototypes(fern, 4, 89)
    stats['fern'] = place(M, coll, protos, fp, 'fern', sink=0.06,
                          scale_jit=(0.8, 1.5), rng=rng)
    _t('fern+grass %d' % stats['fern'])
    # ---- grass and sedge tufts, everywhere the ground is not paved
    gp = _field(1500, 0.22, 97, clump=0.085, water=-0.1, pad=0.8, path=0.75)
    protos = _prototypes(tuft, 5, 101)
    stats['grass'] = place(M, coll, protos, gp, 'grass', sink=0.05,
                           scale_jit=(0.7, 1.5), rng=rng)
    _t('grass %d' % stats['grass'])
    # ---- iris at the pond margin
    ip = _pond_edge(n=90, dist=(0.4, 3.2), seed=103)
    protos = _prototypes(iris_bed, 3, 109)
    stats['iris'] = place(M, coll, protos, ip, 'iris', sink=0.06,
                          scale_jit=(0.8, 1.4), rng=rng)
    _t('iris %d' % stats['iris'])
    return stats


# ------------------------------------------------------------ spot finders
def _field(n, thresh, seed, water=0.4, pad=1.2, path=1.1, max_slope=0.62,
           bbox=BBOX_GARDEN, clump=0.105):
    """Reject-sample points over the garden, clumped by low-frequency noise."""
    rng = np.random.default_rng(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 60:
        tries += 1
        x = rng.uniform(bbox[0], bbox[2])
        y = rng.uniform(bbox[1], bbox[3])
        if LY.water_sd(x, y) < water:
            continue
        if LY.in_zen(x, y, 0.8) or LY.near_pagoda_pad(x, y, pad):
            continue
        if LY.path_dist(x, y) < path:
            continue
        if LY.slope(x, y) > max_slope:
            continue
        if fbm(x * clump, y * clump, octaves=3, seed=seed) < thresh:
            continue
        out.append((x, y, None))
    return out


def _along_paths(offset=(1.8, 3.6), n=48, seed=7, min_slope=0.5):
    """Shrubs and lanterns sit on a band beside the walking route."""
    rng = np.random.default_rng(seed)
    pts = np.vstack([LY.PATHS[k] for k in LY.PATHS])
    out = []
    tries = 0
    while len(out) < n and tries < n * 90:
        tries += 1
        i = int(rng.integers(0, len(pts)))
        j = min(len(pts) - 1, i + 1)
        d = pts[j] - pts[i]
        L = max(1e-6, np.linalg.norm(d))
        nrm = np.array([-d[1], d[0]]) / L
        s = rng.uniform(*offset) * (1 if rng.uniform() < 0.5 else -1)
        x, y = pts[i] + nrm * s
        if LY.water_sd(x, y) < 0.5 or LY.in_zen(x, y, 0.5) or LY.near_pagoda_pad(x, y, 1.0):
            continue
        if LY.slope(x, y) > min_slope:
            continue
        if LY.path_dist(x, y) < 1.2:
            continue
        out.append((x, y, None))
    return out


def _pond_edge(n=80, dist=(0.4, 3.0), seed=5):
    """Reeds and iris hugging the shore line."""
    rng = np.random.default_rng(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 120:
        tries += 1
        x = rng.uniform(LY.POND_C[0] - LY.POND_R - 6, LY.POND_C[0] + LY.POND_R + 6)
        y = rng.uniform(LY.POND_C[1] - LY.POND_R - 6, LY.POND_C[1] + LY.POND_R + 6)
        sd = LY.pond_sd(x, y)
        if not (dist[0] < -sd + 2.4 or abs(sd) < 2.6):
            continue
        if sd < -2.2 or sd > dist[1]:
            continue
        if LY.near_pagoda_pad(x, y, 0.5) or LY.path_dist(x, y) < 0.6:
            continue
        out.append((x, y, None))
    return out
