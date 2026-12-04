"""Vegetation: recurring Japanese garden species built from curved branch
tubes plus alpha-card foliage, and a rule-driven placement engine.

Species: somei-yoshino cherry, full moon maple, Japanese black pine, moso
bamboo, azalea-style shrub mounds, grass / fern / reed ground cover.
"""
import math
import random

from . import util as U
from . import layout as L
from . import rocks as RK

SKR = "M_Sakura"
SKD = "M_SakuraDeep"
MPL = "M_Maple"
PIN = "M_Pine"
BAM = "M_Bamboo"
BML = "M_BambooLeaf"
GRS = "M_Grass"
FRN = "M_Fern"
LIL = "M_Lily"
RED = "M_Reed"
BLL = "M_LeafBall"
BLD = "M_LeafBallDark"
PTL = "M_Petal"

BK_S = "M_BarkSakura"
BK_P = "M_BarkPine"
BK_M = "M_BarkMaple"


# ---------------------------------------------------------------------------
# branch machinery
# ---------------------------------------------------------------------------

def _sample_path(pts, t):
    """Point + tangent along a polyline, t in [0,1] by arc length."""
    seg = [max((pts[i + 1] - pts[i]).length, 1e-9) for i in range(len(pts) - 1)]
    tot = sum(seg)
    target = tot * U.clamp01(t)
    acc = 0.0
    for i, s in enumerate(seg):
        if acc + s >= target:
            f = (target - acc) / s
            p = pts[i].lerp(pts[i + 1], f)
            d = (pts[i + 1] - pts[i]).normalized()
            return p, d
        acc += s
    return pts[-1], (pts[-1] - pts[-2]).normalized()


def grow(comp, mat, p0, d, length, radius, depth, rng, cfg, tips, nodes=None,
         dseg=None):
    """Recursive branch: curved tapered tube + children, collecting tips."""
    p0 = V(p0)
    d = V(d).normalized()
    segs = max(3, int(length * (2.7 if depth == 0 else 1.9)))
    step = length / segs
    pts = [p0]
    cur = V(p0)
    dv = V(d)
    stiff = cfg.get('stiff', 0.62)
    wob = cfg.get('wob', 0.30)
    upb = cfg.get('up', 0.10)
    grav = cfg.get('grav', 0.10)
    for i in range(segs):
        t = (i + 1) / float(segs)
        # wander, plus upward pull (phototropism) and gravity on thick limbs
        j = V(rng.gauss(0, wob), rng.gauss(0, wob), rng.gauss(0, wob * 0.55))
        dv = (dv * stiff + j * (1.0 - stiff) * 0.5).normalized()
        dv = (dv + V(0, 0, upb * (0.4 + t) - grav * (1.0 - t) * depth * 0.35))
        dv = dv.normalized()
        cur = cur + dv * step
        pts.append(cur)
    seg = dseg if dseg else max(4, 9 - depth * 2)
    r_end = radius * cfg.get('taper', 0.66)
    comp.cyl_bend(mat, pts, radius, r_end, seg=seg, caps=(depth == 0),
                  uv_scale=cfg.get('bark_uv', 0.55))
    if nodes is not None and depth <= 1:
        nodes.extend(pts)

    nchild = cfg['children'] if depth == 0 else cfg.get('children_late', 2)
    if depth == 0:
        nchild = max(2, int(nchild * rng.uniform(0.85, 1.25)))
    if depth >= cfg['max_depth']:
        # twig tips: foliage attaches here
        for k in range(3):
            tt = 0.55 + 0.45 * (k / 2.0)
            p, _ = _sample_path(pts, tt)
            tips.append((p, radius, depth))
        return pts
    # branch off along the length, never all at one node
    used = []
    for c in range(nchild):
        t0 = 0.24 + 0.72 * (c + rng.uniform(0.0, 0.8)) / float(max(nchild, 1))
        t0 = U.clamp(t0, 0.12, 0.99)
        if any(abs(t0 - u) < 0.10 for u in used):
            t0 = U.clamp(t0 + 0.16, 0.12, 0.99)
        used.append(t0)
        p, dv0 = _sample_path(pts, t0)
        # lateral spread grows with depth, plus a little randomness
        spread = cfg['angle'] * (1.0 + depth * cfg.get('angle_grow', 0.35))
        az = rng.uniform(0, 2 * math.pi)
        axis = U.frame(dv0, up=V(0, 0, 1))[0]
        axis2 = U.frame(dv0, up=V(0, 0, 1))[1]
        n1 = (axis * math.cos(az) + axis2 * math.sin(az)).normalized()
        nd = (dv0 * math.cos(spread) + n1 * math.sin(spread)).normalized()
        nd = (nd + V(0, 0, cfg.get('child_up', 0.18))).normalized()
        grow(comp, mat, p, nd, length * cfg.get('len_k', 0.62) * rng.uniform(0.8, 1.15),
             radius * cfg.get('rad_k', 0.60), depth + 1, rng, cfg, tips, nodes)
    # terminal stub continuing the parent direction
    p, dv0 = _sample_path(pts, 0.99)
    nd = (dv0 + V(rng.gauss(0, 0.25), rng.gauss(0, 0.25), 0.28)).normalized()
    grow(comp, mat, p, nd, length * 0.42, radius * 0.6, depth + 1, rng, cfg, tips,
         nodes)
    return pts


def root_flare(comp, mat, base, r, rng, n=7, h=0.85):
    """Buttressed roots sinking into the ground."""
    for i in range(n):
        a = 2 * math.pi * i / n + rng.uniform(-0.3, 0.3)
        ln = r * rng.uniform(1.7, 2.9)
        p0 = V(math.cos(a) * r * 0.55, math.sin(a) * r * 0.55, h * 0.9)
        p1 = V(math.cos(a) * ln, math.sin(a) * ln, -0.18)
        mid = V((p0.x + p1.x) * 0.5, (p0.y + p1.y) * 0.5, h * 0.42)
        comp.cyl_bend(mat, [p0, mid, p1], r * 0.62, r * 0.42, seg=6, caps=False,
                      uv_scale=0.5)
    comp.cyl(mat, (base[0], base[1], -0.35), (base[0], base[1], h * 0.5),
             r * 1.55, r * 1.02, seg=12, caps=False, uv_scale=0.5)


def V(x, y=0.0, z=0.0):
    return U.V(x, y, z)


# ---------------------------------------------------------------------------
# canopy foliage
# ---------------------------------------------------------------------------

def card_cluster(comp, mat, p, size, out, rng, n=3, lean_base=0.55,
                 lean_var=0.55, uv=(0, 0, 1, 1), bend=0.16, height_k=1.0):
    """A clump of foliage cards around a point."""
    p = U.V(p)
    yaw0 = rng.uniform(0, math.pi)
    for i in range(n):
        a = yaw0 + math.pi * i / n + rng.uniform(-0.32, 0.32)
        lean = U.clamp(lean_base + rng.uniform(-lean_var, lean_var), -0.4, 1.55)
        off = V(rng.uniform(-0.35, 0.35) * size, rng.uniform(-0.35, 0.35) * size,
                rng.uniform(-0.18, 0.30) * size)
        pp = V(p.x + off.x, p.y + off.y, p.z + off.z)
        comp.card(mat, pp, size * rng.uniform(0.78, 1.18),
                  rot=(0, lean, a), height=size * height_k * rng.uniform(0.8, 1.1),
                  uv_rect=uv, bend=bend * size, segments=1)
    return comp


def canopy(comp, mats, center, radii, tips, rng, n_shell, card_size,
           uv=(0, 0, 1, 1), lean=0.95, size_jit=0.35, shell_bias=0.62,
           per_tip=(2, 4), hollow=0.55):
    """Billowing canopy: cards on a lumpy ellipsoid shell + at branch tips."""
    cx, cy, cz = center
    rx, ry, rz = radii
    m_out, m_in = mats if isinstance(mats, (tuple, list)) else (mats, mats)
    # tip-attached clumps
    for (p, r, d) in tips:
        k = rng.randint(*per_tip)
        pv = U.V(p)
        card_cluster(comp, m_out if rng.random() > 0.35 else m_in,
                     (pv.x, pv.y, pv.z + card_size * 0.25),
                     card_size * rng.uniform(0.75, 1.05), None, rng, n=k,
                     lean_base=lean - 0.35, uv=uv)
    # shell cards
    for i in range(n_shell):
        # even-ish sphere distribution
        u = rng.random() * 2 - 1
        th = rng.random() * 2 * math.pi
        s = math.sqrt(max(0.0, 1 - u * u))
        dx, dy, dz = s * math.cos(th), s * math.sin(th), u
        rr = 1.0 - hollow * 0.42 * rng.random() ** 2
        if rng.random() < shell_bias:
            rr = 1.0 - 0.05 * rng.random()
        px = cx + dx * rx * rr
        py = cy + dy * ry * rr
        pz = cz + dz * rz * rr
        outdir = V(dx / max(rx, 1e-3), dy / max(ry, 1e-3), 0.0)
        if outdir.length < 1e-6:
            outdir = V(1, 0, 0)
        outdir.normalize()
        # upper shell lies flatter, side shell stays vertical for silhouette
        upness = abs(dz)
        lk = lean * (0.35 + 0.75 * upness)
        cs = card_size * rng.uniform(1 - size_jit, 1 + size_jit)
        a = math.atan2(outdir.y, outdir.x) + rng.uniform(-0.6, 0.6)
        mat = m_out if (rr > 0.86 or rng.random() < 0.18) else m_in
        comp.card(mat, V(px, py, pz), cs, rot=(0, lk, a),
                  height=cs * rng.uniform(0.85, 1.15), uv_rect=uv,
                  bend=0.18 * cs, segments=2)
        if rng.random() < 0.34:
            comp.card(mat, V(px, py, pz - cs * 0.16), cs * 0.86,
                      rot=(0, -0.55, a + 1.0), height=cs * 0.8, uv_rect=uv,
                      bend=0.12 * cs, segments=1)
    return comp


# ---------------------------------------------------------------------------
# species
# ---------------------------------------------------------------------------

SAKURA_CFG = dict(max_depth=3, children=4, children_late=2, angle=0.86,
                  angle_grow=0.30, len_k=0.60, rad_k=0.58, stiff=0.55,
                  wob=0.34, up=0.20, grav=0.10, taper=0.62, child_up=0.30,
                  bark_uv=0.5)
MAPLE_CFG = dict(max_depth=3, children=3, children_late=2, angle=0.66,
                 angle_grow=0.26, len_k=0.66, rad_k=0.60, stiff=0.66,
                 wob=0.26, up=0.14, grav=0.06, taper=0.64, child_up=0.16,
                 bark_uv=0.6)
PINE_CFG = dict(max_depth=2, children=3, children_late=2, angle=1.28,
                angle_grow=0.18, len_k=0.70, rad_k=0.56, stiff=0.72,
                wob=0.20, up=0.05, grav=0.24, taper=0.60, child_up=-0.05,
                bark_uv=0.45)


def tree_sakura(comp, x, y, s=1.0, seed=1, z=None):
    """Somei-yoshino: broad, flat-topped, cloud-like canopy."""
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    hgt = 8.4 * s * rng.uniform(0.88, 1.12)
    lean = rng.uniform(-0.14, 0.14)
    az = rng.uniform(0, 2 * math.pi)
    d0 = V(math.cos(az) * lean, math.sin(az) * lean, 1.0).normalized()
    tips = []
    r_trunk = 0.34 * s
    root_flare(comp, BK_S, (x, y), r_trunk, rng, n=8, h=1.0 * s)
    grow(comp, BK_S, (x, y, zg + 0.55 * s), d0, hgt * 0.34, r_trunk, 0, rng,
         SAKURA_CFG, tips)
    # primary limbs launched from the top of the short trunk
    top = V(x + d0.x * hgt * 0.33, y + d0.y * hgt * 0.33, zg + hgt * 0.35)
    nlimb = rng.randint(3, 4)
    for i in range(nlimb):
        a = az + 2 * math.pi * i / nlimb + rng.uniform(-0.4, 0.4)
        inc = rng.uniform(0.80, 1.15)
        dd = V(math.cos(a) * math.sin(inc), math.sin(a) * math.sin(inc),
               math.cos(inc)).normalized()
        grow(comp, BK_S, top, dd, hgt * rng.uniform(0.42, 0.60), r_trunk * 0.62,
             1, rng, SAKURA_CFG, tips)
    # garden specimens are pruned compact: roughly 0.9 x height across
    cs = 1.95 * s
    canopy(comp, (SKR, SKD), (x, y, zg + hgt * 0.72),
           (hgt * 0.47, hgt * 0.45, hgt * 0.27), tips, rng,
           n_shell=int(28 * s * s), card_size=cs, lean=1.02, size_jit=0.30,
           shell_bias=0.66, per_tip=(2, 3), hollow=0.55)
    return len(tips)


def tree_maple(comp, x, y, s=1.0, seed=2, z=None, autumn=None):
    """Full-moon maple: multi-stem, rounded, slightly open crown."""
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    hgt = 5.6 * s * rng.uniform(0.85, 1.15)
    tips = []
    stems = rng.choice([1, 2, 2, 3])
    for k in range(stems):
        a = rng.uniform(0, 2 * math.pi)
        off = 0.0 if stems == 1 else rng.uniform(0.20, 0.48) * s
        sx = x + math.cos(a) * off
        sy = y + math.sin(a) * off
        lean = rng.uniform(0.05, 0.22)
        d0 = V(math.cos(a) * lean, math.sin(a) * lean, 1.0).normalized()
        r0 = 0.20 * s * (1.0 - 0.18 * k)
        if k == 0:
            root_flare(comp, BK_M, (x, y), r0 * 1.25, rng, n=6, h=0.6 * s)
        grow(comp, BK_M, (sx, sy, zg + 0.25 * s), d0,
             hgt * (0.55 if stems == 1 else rng.uniform(0.40, 0.52)), r0, 0,
             rng, MAPLE_CFG, tips)
    cs = 1.20 * s
    canopy(comp, MPL, (x, y, zg + hgt * 0.74),
           (hgt * 0.40, hgt * 0.38, hgt * 0.34), tips, rng,
           n_shell=int(18 * s * s), card_size=cs, lean=0.86, size_jit=0.36,
           shell_bias=0.58, per_tip=(2, 3), hollow=0.62)
    return len(tips)


def tree_pine(comp, x, y, s=1.0, seed=3, z=None):
    """Japanese black pine: bent trunk, horizontal tiers of needle pads."""
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    hgt = 6.6 * s * rng.uniform(0.8, 1.25)
    az = rng.uniform(0, 2 * math.pi)
    r0 = 0.30 * s
    root_flare(comp, BK_P, (x, y), r0, rng, n=6, h=0.7 * s)
    # sculpted trunk: strong lower bend, gentle S above
    npts = 9
    pts = []
    cur = V(x, y, zg - 0.10)
    d = V(math.cos(az) * 0.30, math.sin(az) * 0.30, 1.0).normalized()
    bend_sched = [0.34, 0.30, 0.10, -0.16, -0.22, -0.10, 0.06, 0.10]
    for i in range(npts):
        step = hgt / (npts - 1)
        b = bend_sched[i % len(bend_sched)]
        # bend within a vertical plane containing `az`
        lat = V(-math.sin(az), math.cos(az), 0.0)
        d = (d + lat * b * 0.30 + V(0, 0, 0.10)).normalized()
        cur = cur + d * step
        pts.append(V(cur.x, cur.y, cur.z))
    prof = [r0 * (1.0 - 0.72 * i / float(npts - 1)) for i in range(npts)]
    comp.cyl_bend(BK_P, [V(x, y, zg - 0.10)] + pts, r0, r0 * 0.26, seg=12,
                  caps=False, uv_scale=0.45, radii=prof)
    # branches: horizontal tiers, each carrying one or two needle pads
    pads = []
    tiers = rng.randint(3, 5)
    for ti in range(tiers):
        t = 0.30 + 0.66 * ti / float(max(tiers - 1, 1))
        p, dv = _sample_path([V(x, y, zg - 0.10)] + pts, t)
        r_branch = max(prof[0] * (1.0 - t) * 0.8, 0.05)
        narm = rng.randint(1, 3)
        for ai in range(narm):
            a = az + rng.uniform(0, 2 * math.pi)
            inc = rng.uniform(1.15, 1.52)
            dd = V(math.cos(a) * math.sin(inc), math.sin(a) * math.sin(inc),
                   math.cos(inc)).normalized()
            tl = []
            grow(comp, BK_P, p, dd, hgt * rng.uniform(0.26, 0.46) * (1.15 - t * 0.4),
                 r_branch, 0, rng, PINE_CFG, tl)
            if tl:
                pe = tl[-1][0]
                pads.append((pe, (0.55 + 0.55 * (1.0 - t)) * s))
    # apex pad
    pads.append(((pts[-1].x, pts[-1].y, pts[-1].z + 0.30 * s), 0.85 * s))
    for (pe, sc) in pads:
        # a matsu "needle pad": flat disc of cards with a drooping rim
        base_r = 1.35 * s * sc
        n = rng.randint(4, 6)
        for i in range(n):
            a = 2 * math.pi * i / n + rng.uniform(-0.25, 0.25)
            d = base_r * rng.uniform(0.30, 0.72)
            sz = base_r * rng.uniform(1.25, 1.6)
            comp.card(PIN, V(pe[0] + math.cos(a) * d, pe[1] + math.sin(a) * d,
                             pe[2] + rng.uniform(-0.05, 0.14) * sc),
                      sz, rot=(0, rng.uniform(1.42, 1.57), a),
                      height=sz * rng.uniform(0.85, 1.05), bend=0.07 * sz,
                      segments=2)
        # rim cards tilt down so the pad reads as a cloud, not a plate
        for i in range(3):
            a = rng.uniform(0, 2 * math.pi)
            sz = base_r * rng.uniform(0.9, 1.2)
            comp.card(PIN, V(pe[0] + math.cos(a) * base_r * 0.95,
                             pe[1] + math.sin(a) * base_r * 0.95,
                             pe[2] - 0.05 * sc),
                      sz, rot=(0, rng.uniform(0.95, 1.22), a),
                      height=sz * 0.95, bend=0.10 * sz, segments=2)
        # dark underside cards
        sz = base_r * 1.5
        comp.card(PIN, V(pe[0], pe[1], pe[2] - 0.16 * sc), sz,
                  rot=(0, rng.uniform(1.50, 1.57), rng.uniform(0, 3.14)),
                  height=sz, segments=1)
    return len(pads)


def bamboo_cluster(comp, x, y, r=5.0, n=18, seed=4, s=1.0, z=None):
    """Moso bamboo grove patch: straight tapered culms with node rings."""
    rng = random.Random(seed)
    placed = 0
    for i in range(n):
        a = rng.uniform(0, 2 * math.pi)
        rr = r * math.sqrt(rng.random())
        cx = x + math.cos(a) * rr
        cy = y + math.sin(a) * rr
        if L.slope_at(cx, cy) > 0.30:
            continue
        zg = (L.height_at(cx, cy) if z is None else z)
        h = rng.uniform(6.2, 10.5) * s
        rad = rng.uniform(0.055, 0.088) * s
        lean = rng.uniform(0.0, 0.10)
        la = rng.uniform(0, 2 * math.pi)
        d = V(math.cos(la) * lean, math.sin(la) * lean, 1.0).normalized()
        # gently curved culm
        pts = []
        cur = V(cx, cy, zg - 0.2)
        dv = V(d)
        kseg = 7
        for k in range(kseg):
            dv = (dv + V(rng.gauss(0, 0.020), rng.gauss(0, 0.020), 0)).normalized()
            cur = cur + dv * (h / kseg)
            pts.append(V(cur.x, cur.y, cur.z))
        radii = [rad * (1.0 - 0.55 * k / float(kseg)) for k in range(kseg)]
        comp.cyl_bend(BAM, [V(cx, cy, zg - 0.2)] + pts, rad, rad * 0.42, seg=8,
                      caps=False, uv_scale=1.0, radii=radii)
        # node rings
        nn = int(h / 0.78)
        for k in range(1, nn):
            t = k / float(nn)
            p, _ = _sample_path([V(cx, cy, zg - 0.2)] + pts, t)
            rr2 = rad * (1.0 - 0.55 * t) * 1.16
            comp.torus(BAM, (p.x, p.y, p.z), rr2, rr2 * 0.20, n=8, m=4,
                       uv_scale=2.0)
        # leaves on the upper 55%
        nl = rng.randint(7, 12)
        for k in range(nl):
            t = rng.uniform(0.42, 0.99)
            p, _ = _sample_path([V(cx, cy, zg - 0.2)] + pts, t)
            a = rng.uniform(0, 2 * math.pi)
            sz = rng.uniform(0.55, 1.05) * s
            comp.card(BML, V(p.x + math.cos(a) * 0.18, p.y + math.sin(a) * 0.18,
                             p.z), sz, rot=(0, rng.uniform(0.55, 1.25), a),
                      height=sz * rng.uniform(0.9, 1.4), bend=0.22 * sz,
                      segments=2)
        placed += 1
    return placed


def shrub(comp, x, y, s=1.0, seed=5, z=None, dark=False):
    """Mounded azalea-style shrub: dense card blob, neatly pruned look."""
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    rx = rng.uniform(0.75, 1.25) * s
    rz = rx * rng.uniform(0.55, 0.75)
    mat = BLD if dark else BLL
    n = int(14 * s * s) + 6
    for i in range(n):
        u = rng.random() * 2 - 1
        th = rng.random() * 2 * math.pi
        ss = math.sqrt(max(0.0, 1 - u * u))
        k = rng.uniform(0.72, 1.0)
        px = x + ss * math.cos(th) * rx * k
        py = y + ss * math.sin(th) * rx * k
        pz = zg + rz * 0.72 + u * rz * k
        sz = rng.uniform(0.62, 1.05) * s
        a = math.atan2(py - y, px - x) + rng.uniform(-0.6, 0.6)
        comp.card(mat, V(px, py, pz), sz, rot=(0, rng.uniform(0.6, 1.4), a),
                  height=sz, bend=0.14 * sz, segments=2)
    return n


def grassTuft(comp, x, y, s=1.0, seed=6, z=None, mat=None):
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    h = rng.uniform(0.30, 0.66) * s
    a = rng.uniform(0, math.pi)
    comp.card_cross(mat or GRS, V(x, y, zg - 0.03), h * rng.uniform(0.8, 1.2),
                    height=h, rot=(0, 0, a), n=2, bend=0.16 * h)
    return 1


def fernClump(comp, x, y, s=1.0, seed=7, z=None):
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    n = rng.randint(3, 5)
    for i in range(n):
        a = rng.uniform(0, 2 * math.pi)
        h = rng.uniform(0.42, 0.78) * s
        off = rng.uniform(0.05, 0.22) * s
        comp.card(FRN, V(x + math.cos(a) * off, y + math.sin(a) * off, zg - 0.02),
                  h * rng.uniform(1.1, 1.5), rot=(0, rng.uniform(0.45, 1.05), a),
                  height=h, bend=0.30 * h, segments=2)
    return n


def reedClump(comp, x, y, s=1.0, seed=8, z=None):
    rng = random.Random(seed)
    zg = (L.height_at(x, y) if z is None else z)
    n = rng.randint(4, 8)
    for i in range(n):
        a = rng.uniform(0, 2 * math.pi)
        h = rng.uniform(0.9, 1.8) * s
        off = rng.uniform(0.0, 0.34) * s
        comp.card(RED, V(x + math.cos(a) * off, y + math.sin(a) * off, zg - 0.05),
                  h * rng.uniform(0.34, 0.5), rot=(0, rng.uniform(-0.16, 0.20), a),
                  height=h, bend=0.10 * h, segments=3)
    return n


def lilyPad(comp, x, y, s=1.0, seed=9, z=None):
    rng = random.Random(seed)
    zg = (L.WATER_LEVEL if z is None else z) + 0.02
    n = rng.randint(1, 3)
    for i in range(n):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.0, 0.55) * s
        r = rng.uniform(0.26, 0.52) * s
        comp.card(LIL, V(x + math.cos(a) * d, y + math.sin(a) * d,
                         zg + rng.uniform(0.0, 0.02)),
                  r * 2.0, rot=(0, rng.uniform(1.48, 1.57), a), height=r * 2.0,
                  uv_rect=(0, 0, 1, 1), segments=1)
    return n


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------

class Placer:
    """Jittered-grid candidate sampler with exclusion radii and site rules."""

    def __init__(self, seed=99, r=None, cross_d=3.0):
        self.rng = random.Random(seed)
        self.r = r if r is not None else random.Random(seed)
        self.used = []
        self.others = []
        self.cross_d = cross_d
        self.cands = self._candidates()

    def _candidates(self):
        pts = []
        step = 3.4
        rr = getattr(L, "PLANT_R", L.MAP_R - 6.0)
        n = int(rr * 2 / step)
        for j in range(n):
            for i in range(n):
                x = -rr + step * (i + 0.5) + self.r.uniform(-1.4, 1.4)
                y = -rr + step * (j + 0.5) + self.r.uniform(-1.4, 1.4)
                if math.hypot(x, y) > rr:
                    continue
                pts.append((x, y))
        self.r.shuffle(pts)
        return pts

    def free(self, x, y, min_d):
        """`used` is this species' own spacing; `others` is everything else,
        which only needs a small gap so species can interleave in groups."""
        for (ux, uy) in self.used:
            if (ux - x) ** 2 + (uy - y) ** 2 < min_d * min_d:
                return False
        cd = self.cross_d
        if cd > 0.0:
            for (ux, uy) in self.others:
                if (ux - x) ** 2 + (uy - y) ** 2 < cd * cd:
                    return False
        return True

    def next_species(self):
        self.others.extend(self.used)
        self.used = []

    def pick(self, min_d=6.0, pref=None, avoid=None, max_tries=4000,
             on_paths=False, near=None, near_r=999, min_slope=0.0,
             max_slope=0.34):
        for _ in range(max_tries):
            x, y = self.cands[self.r.randrange(len(self.cands))]
            if not self.free(x, y, min_d):
                continue
            if not on_paths and L.blocked(x, y):
                continue
            sl = L.slope_at(x, y)
            if sl > max_slope or sl < min_slope:
                continue
            if near and math.hypot(x - near[0], y - near[1]) > near_r:
                continue
            if avoid:
                bad = False
                for (ax, ay, ar) in avoid:
                    if math.hypot(x - ax, y - ay) < ar:
                        bad = True
                        break
                if bad:
                    continue
            if pref is not None and self.r.random() > pref(x, y):
                continue
            self.used.append((x, y))
            return (x, y)
        return None
