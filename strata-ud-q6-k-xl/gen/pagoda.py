"""Five-storey Japanese pagoda (五重塔).

Everything is parametric: a shared curved-roof surface (concave slope, swept-up
corners) is used both to mesh the roofs and to place every other element, so
storeys always sit correctly inside the eaves above them.

Components: stone plinth + stairs, per-storey columns / entablature / tokoyo
brackets / plaster walls / lattice windows and doors / veranda railings,
tiled roofs with individual round tiles, eave caps, exposed rafters, oni-gawara
ridge-end tiles, chidori-hafu gable ornaments, and the gilded sorin finial.
"""
import math
import random

from . import util as U
from . import layout as L
from . import rocks as RK
from .util import V, M, Matrix

LAQ = "M_Lacquer"
LQD = "M_LacquerDark"
WOD = "M_Wood"
WODK = "M_WoodDark"
PLA = "M_Plaster"
SLB = "M_Slab"
RFT = "M_RoofTile"
RRD = "M_RoofRidge"
GLD = "M_Gold"
BRZ = "M_Bronze"
PNR = "M_Paper"
IRN = "M_Iron"

STORY_W = [5.50, 4.62, 3.86, 3.20, 2.62]      # half-width of each storey body
STORY_H = [4.20, 3.62, 3.10, 2.70, 2.42]      # column height
ROOF_R = [8.05, 6.62, 5.42, 4.40, 3.55]       # eave half-span
ROOF_r = [2.75, 2.20, 1.75, 1.35, 0.95]       # ridge half-length
ROOF_Q = [2.05, 2.10, 2.15, 2.20, 2.10]       # slope concavity
ROOF_LIFT = [1.22, 1.02, 0.85, 0.70, 0.76]
ROOF_RISE = [2.72, 2.30, 1.92, 1.58, 1.86]    # eave -> ridge
BRACKET_H = [0.86, 0.74, 0.64, 0.56, 0.52]    # structural band above columns
PLINTH_H = L.PAD_H


# ---------------------------------------------------------------------------
# roof surface
# ---------------------------------------------------------------------------

class Roof:
    """Hip roof over a square plan: swept concave slope, lifted corners."""

    def __init__(self, center, ze, zr, R, r, q=2.1, lift=1.0, ext=0.13,
                 cm=2.6, ncols=232, ntiles=15, cmid=0.30, pb=1.32):
        self.c = V(center[0], center[1], 0.0)
        self.ze, self.zr = ze, zr
        self.R, self.r = R, r
        self.q, self.lift, self.ext, self.cmid = q, lift, ext, cmid
        self.pb = pb
        self.ncols = int(ncols)
        self.nt = ntiles
        self.rb = max(0.16, 0.10 * r)          # ridge half-depth
        self.t0 = 0.055
        self._cols = None

    # -- plan shape -------------------------------------------------------
    def _ab(self, t):
        a = self.r + (self.R - self.r) * (t ** 0.92)
        b = self.rb + (self.R - self.rb) * (t ** self.pb)
        return a, b

    def _corner_weight(self, ang, a, b):
        # peaks on the diagonals of the (a,b) rectangle
        c = math.cos(2.0 * math.atan2(math.sin(ang) / max(b, 1e-4),
                                     math.cos(ang) / max(a, 1e-4)))
        w = (1.0 - abs(c)) * 0.5
        return w ** self.cmid

    def pt(self, t, ang):
        a, b = self._ab(t)
        w = self._corner_weight(ang, a, b)
        k = 1.0 + self.ext * (t ** 2.4) * w
        rc = min(b, self.cmid * a)
        rr = _rect_radius(a, b, rc, ang) * k
        x = self.c.x + math.cos(ang) * rr
        y = self.c.y + math.sin(ang) * rr
        z = self.ze + (self.zr - self.ze) * ((1.0 - t) ** self.q) + \
            self.lift * w * (t ** 2.0)
        return V(x, y, z)

    def normal(self, t, ang, e=0.004):
        p = self.pt(t, ang)
        pa = self.pt(t, ang + e)
        pt_ = self.pt(min(1.0, t + e), ang)
        du = pa - p
        dv = pt_ - p
        n = du.cross(dv)
        if n.length < 1e-9:
            return V(0, 0, 1)
        n.normalize()
        if n.z < 0:
            n = -n
        return n

    def columns(self):
        """Evenly spaced (angle, weight) pairs along the eave perimeter."""
        if self._cols is not None:
            return self._cols
        n = self.ncols
        # parameterise by arc length of the eave plan so tiles are evenly spaced
        pts = []
        for i in range(n):
            ang = 2 * math.pi * i / n
            a, b = self._ab(1.0)
            rc = min(b, self.cmid * a)
            rr = _rect_radius(a, b, rc, ang)
            pts.append((ang, rr))
        # re-sample to equal arc spacing
        arc = [0.0]
        for i in range(1, n + 1):
            a0, r0 = pts[i - 1]
            a1, r1 = pts[i % n]
            p0 = V(math.cos(a0) * r0, math.sin(a0) * r0, 0)
            p1 = V(math.cos(a1) * r1, math.sin(a1) * r1, 0)
            arc.append(arc[-1] + (p1 - p0).length)
        total = arc[-1]
        cols = []
        j = 0
        for i in range(n):
            target = total * i / n
            while j < n - 1 and arc[j + 1] < target:
                j += 1
            f = 0.0 if arc[j + 1] == arc[j] else (target - arc[j]) / max(arc[j + 1] - arc[j], 1e-9)
            cols.append(2 * math.pi * (j + f) / n)
        self._cols = cols
        return cols

    def eave_spacing(self):
        return (4.0 * 2.0 * self.R) / float(self.ncols)


def _rect_radius(a, b, rc, ang):
    """Distance from the centre to a rounded rectangle along direction `ang`."""
    cx, sy = math.cos(ang), math.sin(ang)
    ax, ay = abs(cx), abs(sy)
    rc = max(1e-6, min(rc, a, b))
    ix, iy = max(a - rc, 0.0), max(b - rc, 0.0)
    if ay < 1e-7:
        return a / max(ax, 1e-9)
    if ax < 1e-7:
        return b / max(ay, 1e-9)
    # flat side x = a ?
    t1 = a / ax
    if t1 * ay <= iy + 1e-9:
        return t1
    # flat side y = b ?
    t2 = b / ay
    if t2 * ax <= ix + 1e-9:
        return t2
    # corner arc: circle of radius rc centred at (ix, iy), far intersection
    A = ax * ax + ay * ay
    D = ax * ix + ay * iy
    C = ix * ix + iy * iy - rc * rc
    disc = D * D - A * C
    if disc < 0:
        disc = 0.0
    return (D + math.sqrt(disc)) / A


# ---------------------------------------------------------------------------
# roof builders
# ---------------------------------------------------------------------------

def build_roof(comp, roof, tile_spacing=0.30, tiles=True, rafters=True,
               caps=True, soffit=True, ridge_ornament=True, eave_th=0.115,
               wall_w=3.0):
    """Emit one complete tiled roof into `comp`."""
    cols = roof.columns()
    n = len(cols)
    ts = [roof.t0 + (1.0 - roof.t0) * k / roof.nt for k in range(roof.nt + 1)]

    # ---- tile-deck surface (top) -----------------------------------------
    uv_w = 2.4          # metres of roof per texture tile (8 tile columns)
    uv_h = 2.95         # metres of slope per texture tile (8 courses)
    rows, uvs = [], []
    arc = 0.0
    for k, t in enumerate(ts):
        row, uvrow = [], []
        for i in range(n):
            p = roof.pt(t, cols[i])
            row.append(p)
            uvrow.append((i * roof.eave_spacing() / uv_w, arc / uv_h))
        rows.append(row)
        uvs.append(uvrow)
        if k > 0:
            arc += _avg_step(ts[k - 1], t, roof, cols)
    gg = comp.g(RFT)
    gg.strip(rows, uvs)

    # ---- individual round tiles (半瓦) over the outer 62% of the slope ----
    if tiles:
        i0 = int(len(ts) * 0.34)
        rad = tile_spacing * 0.5
        nseg = 4
        trow = []
        tuvs = []
        arc2 = 0.0
        for k in range(i0, len(ts)):
            t = ts[k]
            col_ring = []
            uvcol = []
            for i in range(n):
                p = roof.pt(t, cols[i])
                nrm = roof.normal(t, cols[i])
                # across direction (tangential, in plan)
                p2 = roof.pt(t, cols[i] + 0.002)
                tg = (p2 - p)
                tg.z = 0.0
                if tg.length < 1e-9:
                    tg = V(1, 0, 0)
                tg.normalize()
                base = p + nrm * (rad * 0.42)
                prof = []
                for s in range(nseg + 1):
                    ph = math.pi * s / nseg
                    prof.append(base + nrm * (rad * 0.55 * math.cos(ph) * 0.0) +
                                nrm * (rad * 0.62 * math.sin(ph)) +
                                tg * (rad * 0.92 * math.cos(ph)))
                col_ring.append(prof)
            trow.append(col_ring)
            if k > i0:
                arc2 += _avg_step(ts[k - 1], t, roof, cols)
            tuvs.append(arc2)
        # stitch: each round tile is a half-cylinder strip running down the slope
        eu = roof.eave_spacing()
        for i in range(n):
            u0 = (i * eu + rad) / uv_w
            u1 = (i * eu + eu - rad) / uv_w
            for k in range(len(trow) - 1):
                for si in range(nseg):
                    a = trow[k][i][si]
                    b = trow[k][i][si + 1]
                    c = trow[k + 1][i][si + 1]
                    d = trow[k + 1][i][si]
                    ua = u0 + (u1 - u0) * si / nseg
                    ub = u0 + (u1 - u0) * (si + 1) / nseg
                    gg.add_face([a, b, c, d],
                                [(tuvs[k] / uv_h, ua), (tuvs[k] / uv_h, ub),
                                 (tuvs[k + 1] / uv_h, ub), (tuvs[k + 1] / uv_h, ua)])
        # round eave-end caps (丸瓦 / 軒丸瓦)
        if caps:
            for i in range(n):
                p = roof.pt(1.0, cols[i])
                nrm = roof.normal(1.0, cols[i])
                p2 = roof.pt(1.0, cols[i] + 0.003)
                tg = p2 - p
                tg.z = 0.0
                if tg.length > 1e-9:
                    tg.normalize()
                ctr = p + nrm * (rad * 0.66) + V(0, 0, -rad * 0.10)
                up = nrm.cross(tg)
                if up.z < 0:
                    up = -up
                rr = rad * 1.16
                seg = 7
                for s in range(seg):
                    a0 = 2 * math.pi * s / seg
                    a1 = 2 * math.pi * (s + 1) / seg
                    q0 = ctr + tg * math.cos(a0) * rr + up * math.sin(a0) * rr * 0.9
                    q1 = ctr + tg * math.cos(a1) * rr + up * math.sin(a1) * rr * 0.9
                    gg.add_face([ctr, q0, q1])

    # ---- fascia, soffit and rafters under the eave ------------------------
    eave = [roof.pt(1.0, a) for a in cols]
    fall = V(0, 0, -eave_th)
    fasc = [p + fall for p in eave]
    gf = comp.g(WODK)
    for i in range(n):
        i2 = (i + 1) % n
        gf.add_face([eave[i], eave[i2], fasc[i2], fasc[i]],
                    [(i * 0.3 / 2.0, 0.0), (i2 * 0.3 / 2.0, 0.0),
                     (i2 * 0.3 / 2.0, 0.12), (i * 0.3 / 2.0, 0.12)])
    if soffit:
        # the ceiling of the eave (映し) runs from the fascia back to the wall,
        # kept just under the tile deck so it never breaks through the roof
        t_in = _t_at_radius(roof, wall_w + 0.30)
        t_in = min(0.90, max(roof.t0 + 0.05, t_in))
        drop = max(0.42, 0.30 + 0.055 * roof.R)
        inner = []
        for i in range(n):
            p_in_deck = roof.pt(t_in, cols[i])
            inner.append(p_in_deck + V(0, 0, -drop))
        for i in range(n):
            i2 = (i + 1) % n
            gf.add_face([fasc[i], inner[i], inner[i2], fasc[i2]],
                        [(fasc[i].x * 0.4, fasc[i].y * 0.4),
                         (inner[i].x * 0.4, inner[i].y * 0.4),
                         (inner[i2].x * 0.4, inner[i2].y * 0.4),
                         (fasc[i2].x * 0.4, fasc[i2].y * 0.4)])
        if rafters:
            # exposed rafters (垂木) every ~0.36 m, projecting to the fascia
            step = max(1, int(round(0.36 / roof.eave_spacing())))
            for i in range(0, n, step):
                p_out = fasc[i] + V(0, 0, -0.045)
                p_in = inner[i] + V(0, 0, 0.03)
                q = (p_in + p_out) * 0.5
                d = p_in - p_out
                comp.box_run(WOD, p_out + V(0, 0, 0.055), p_in + V(0, 0, 0.055),
                             0.125, 0.115, bevel=0.02, bseg=1, uv_scale=0.9)

    # ---- ridge: cap beam + oni-gawara end tiles --------------------------
    if ridge_ornament:
        a0, b0 = roof._ab(roof.t0)
        z_ridge = roof.zr + 0.10
        # 箱棟 box ridge
        comp.box(RRD, (roof.c.x, roof.c.y, z_ridge),
                 (2.0 * (a0 + 0.30), 0.62, 0.42), bevel=0.07, bseg=2,
                 uv_scale=0.8)
        comp.box(RRD, (roof.c.x, roof.c.y, z_ridge + 0.30),
                 (2.0 * (a0 + 0.16), 0.34, 0.24), bevel=0.05, bseg=2,
                 uv_scale=0.8)
        for sgn in (-1, 1):
            x = roof.c.x + sgn * (a0 + 0.42)
            # oni-gawara: eaves-end tile with a curled crest
            comp.box(RFT, (x, roof.c.y, z_ridge + 0.05), (0.34, 0.86, 0.80),
                     bevel=0.10, bseg=2, uv_scale=0.9)
            comp.cyl(RFT, (x, roof.c.y - 0.42, z_ridge + 0.35),
                     (x, roof.c.y - 0.42, z_ridge + 0.86), 0.30, 0.20, seg=10)
            comp.cyl(RFT, (x, roof.c.y + 0.42, z_ridge + 0.35),
                     (x, roof.c.y + 0.42, z_ridge + 0.86), 0.30, 0.20, seg=10)
    return comp


def _avg_step(t0, t1, roof, cols):
    s = 0.0
    k = max(1, len(cols) // 32)
    for i in range(0, len(cols), k):
        s += (roof.pt(t1, cols[i]) - roof.pt(t0, cols[i])).length
    return s / max(1, len(range(0, len(cols), k)))


# ---------------------------------------------------------------------------
# structural details
# ---------------------------------------------------------------------------

def tokyo_bracket(comp, x, y, z, sc=1.0, along=0.0, corner=False, mat=LAQ):
    """A bracket set (斗拱) under the eave: bearing blocks + curved arms."""
    w = 0.30 * sc
    # lower bearing block
    comp.box(mat, (x, y, z + 0.11 * sc), (w, w, 0.22 * sc), bevel=0.03 * sc,
             bseg=1, uv_scale=1.6)
    z1 = z + 0.22 * sc
    # first arm (curved): along `along` axis
    ln = 0.92 * sc
    ca, sa = math.cos(along), math.sin(along)
    p0 = (x - ca * ln * 0.5, y - sa * ln * 0.5, z1 + 0.02)
    p1 = (x + ca * ln * 0.5, y + sa * ln * 0.5, z1 + 0.02)
    comp.box_run(mat, p0, p1, 0.20 * sc, 0.16 * sc, bevel=0.025 * sc, bseg=1,
                 uv_scale=1.6)
    # two blocks on the arm ends, then a longer arm across
    z2 = z1 + 0.16 * sc
    for sgn in (-1, 1):
        bx = x + ca * ln * 0.42 * sgn
        by = y + sa * ln * 0.42 * sgn
        comp.box(mat, (bx, by, z2 + 0.09 * sc), (0.24 * sc, 0.24 * sc, 0.18 * sc),
                 bevel=0.025 * sc, bseg=1, uv_scale=1.6)
    ln2 = 1.34 * sc
    a2 = along + math.pi / 2
    c2, s2 = math.cos(a2), math.sin(a2)
    comp.box_run(mat, (x - c2 * ln2 * 0.5, y - s2 * ln2 * 0.5, z2 + 0.26 * sc),
                 (x + c2 * ln2 * 0.5, y + s2 * ln2 * 0.5, z2 + 0.26 * sc),
                 0.18 * sc, 0.15 * sc, bevel=0.025 * sc, bseg=1, uv_scale=1.6)
    # small struts rising at the ends of the long arm
    for sgn in (-1, 1):
        bx = x + c2 * ln2 * 0.44 * sgn
        by = y + s2 * ln2 * 0.44 * sgn
        comp.box_run(mat, (bx, by, z2 + 0.34 * sc), (bx, by, z2 + 0.52 * sc),
                     0.15 * sc, 0.13 * sc, bevel=0.02 * sc, bseg=1, uv_scale=1.6)
    if corner:
        # diagonal strut reaching toward the corner rafter
        da = along + math.pi / 4
        comp.box_run(mat, (x, y, z1 + 0.05),
                     (x + math.cos(da) * 0.95 * sc, y + math.sin(da) * 0.95 * sc,
                      z1 + 0.52 * sc), 0.17 * sc, 0.15 * sc, bevel=0.025 * sc,
                     bseg=1, uv_scale=1.6)
        comp.box(mat, (x + math.cos(da) * 0.95 * sc, y + math.sin(da) * 0.95 * sc,
                       z1 + 0.58 * sc), (0.26 * sc, 0.26 * sc, 0.18 * sc),
                 bevel=0.03 * sc, bseg=1, uv_scale=1.6)
    return z2 + 0.41 * sc


def column(comp, x, y, z0, z1, r=0.26, taper=0.82, seg=14, mat=LAQ,
           base=True):
    """Tapered column with entasis and a stone plinth block."""
    if base:
        comp.box(SLB, (x, y, z0 + 0.09), (r * 2.9, r * 2.9, 0.18),
                 bevel=0.03, bseg=1, uv_scale=1.1)
    prof = []
    n = 8
    for i in range(n + 1):
        t = i / float(n)
        tt = t
        r_ = r * (1.0 - (1.0 - taper) * tt ** 1.25)
        r_ *= 1.0 + 0.055 * math.sin(math.pi * (0.15 + 0.7 * tt))   # entasis
        prof.append((r_, (z1 - z0) * tt))
    comp.revolve(mat, prof, center=(x, y, z0), seg=seg, uv_scale=0.75,
                 closed=False)
    return comp


def lattice_panel(comp, mat, x, y, z, w, h, bars_x=6, bars_y=8, thick=0.030,
                 frame=0.075, face='Y', depth=0.06):
    """Lattice (格子) screen: frame + thin bars, used for windows/doors."""
    if face == 'Y':
        nx, ny = V(1, 0, 0), V(0, 1, 0)
    elif face == 'X':
        nx, ny = V(0, 1, 0), V(1, 0, 0)
    else:
        nx, ny = V(1, 0, 0), V(0, 1, 0)
    c0 = V(x, y, z)
    p_a = c0 - nx * w * 0.5
    p_b = c0 + nx * w * 0.5
    comp.box_run(mat, p_a + V(0, 0, 0), p_b + V(0, 0, 0), frame, thick * 2.6,
                 bevel=0.008, uv_scale=2.4)
    comp.box_run(mat, p_a + V(0, 0, h), p_b + V(0, 0, h), frame, thick * 2.6,
                 bevel=0.008, uv_scale=2.4)
    for sgn in (-1, 1):
        p = c0 + nx * w * 0.5 * sgn
        comp.box_run(mat, p + V(0, 0, 0), p + V(0, 0, h), frame, thick * 2.6,
                     bevel=0.008, uv_scale=2.4)
    # vertical bars
    for i in range(1, bars_x):
        t = i / float(bars_x)
        p = c0 - nx * w * 0.5 + nx * w * t
        comp.box_run(mat, p + V(0, 0, 0.01), p + V(0, 0, h - 0.01),
                     thick, thick * 1.7, bevel=0.006, uv_scale=3.0)
    # horizontal bars
    for j in range(1, bars_y):
        t = j / float(bars_y)
        comp.box_run(mat, c0 - nx * w * 0.5 + V(0, 0, h * t),
                     c0 + nx * w * 0.5 + V(0, 0, h * t), thick * 0.8,
                     thick * 1.5, bevel=0.006, uv_scale=3.0)
    return comp


def railing(comp, mat, pts, z, h=0.86, post_step=0.62, top_w=0.11):
    """Balustrade: posts, double rail and a decorative cap."""
    pts = [V(p[0], p[1], 0) for p in pts]
    # posts
    for i in range(len(pts)):
        p = pts[i]
        comp.box(mat, (p.x, p.y, z + h * 0.5), (0.10, 0.10, h), bevel=0.015,
                 bseg=1, uv_scale=2.2)
    # rails along the polyline
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        for hf, wd in ((h, top_w), (h * 0.52, top_w * 0.8)):
            comp.box_run(mat, (a.x, a.y, z + hf), (b.x, b.y, z + hf),
                         wd, wd * 0.75, bevel=0.014, bseg=1, uv_scale=2.2)
        # fine balusters
        ln = (b - a).length
        nn = max(1, int(ln / post_step))
        for k in range(1, nn):
            t = k / float(nn)
            p = a.lerp(b, t)
            comp.box(mat, (p.x, p.y, z + h * 0.26), (0.045, 0.045, h * 0.5),
                     bevel=0.008, uv_scale=3.0)
    return comp


# ---------------------------------------------------------------------------
# the pagoda as a whole
# ---------------------------------------------------------------------------

def build_pagoda(coll_name="Pagoda", detail=1.0):
    """Returns (object, top_z)."""
    rng = random.Random(777)
    comp = U.Comp("pagoda")
    cx, cy = L.PAGODA
    z_pad = PLINTH_H

    # ---------------- plinth (基壇) ---------------------------------------
    build_plinth(comp, cx, cy, z_pad)

    # ---------------- storeys ---------------------------------------------
    z_base = z_pad
    roofs = []
    for i in range(5):
        w = STORY_W[i]
        h = STORY_H[i]
        bh = BRACKET_H[i]
        ze = z_base + h + bh * 0.30
        zr = ze + ROOF_RISE[i] * (1.0 if i < 4 else 1.0)
        roof = Roof((cx, cy), ze, zr, ROOF_R[i], ROOF_r[i], q=ROOF_Q[i],
                    lift=ROOF_LIFT[i], ncols=int(210 - i * 26), ntiles=14)
        roofs.append(roof)
        build_storey(comp, i, roof, z_base, w, h, bh, detail)
        build_roof(comp, roof, tile_spacing=max(0.22, roof.eave_spacing()),
                   tiles=True, rafters=detail > 0.5, caps=detail > 0.7,
                   wall_w=w)
        # next storey rises from the roof deck at its own half-width
        t_at_w = _t_at_radius(roof, STORY_W[i + 1]) if i < 4 else 0
        z_base = roof.ze + (roof.zr - roof.ze) * ((1.0 - t_at_w) ** roof.q) + 0.02

    # ---------------- finial (相輪) ---------------------------------------
    top_z = build_finial(comp, cx, cy, roofs[-1])

    # ---------------- hanging ornaments + small fittings ------------------
    for i, roof in enumerate(roofs):
        if detail < 0.5 and i < 3:
            continue
        for k in range(4):
            ang = math.pi / 4 + k * math.pi / 2
            p = roof.pt(0.94, ang)
            nrm = roof.normal(0.94, ang)
            hang = p + V(0, 0, -0.42)
            comp.cyl(BRZ, (p.x, p.y, p.z - 0.02), (p.x, p.y, hang.z), 0.012,
                     0.012, seg=6, caps=False)
            comp.sphere(GLD, (p.x, p.y, hang.z - 0.05), 0.085,
                        seg=8, ring=6, uv_scale=2.0)
            comp.cyl(GLD, (p.x, p.y, hang.z - 0.10), (p.x, p.y, hang.z - 0.21),
                     0.075, 0.030, seg=8)

    ob = comp.to_mesh("Pagoda", [LAQ, LQD, WOD, WODK, PLA, SLB, RFT, RRD,
                                 GLD, BRZ, PNR, IRN], coll_name)
    if ob:
        U.smooth(ob, 38)
        _pagoda_colors(ob)
    return ob, top_z, roofs


def build_plinth(comp, cx, cy, z_top):
    """Raised, battered stone terrace with moulded courses and steps."""
    half = PAD_HALF = 9.5
    # main body with a sloped (battered) face
    prof = [(0.0, -0.62), (half + 0.90, -0.62), (half + 0.70, -0.22),
            (half + 0.38, 0.06), (half + 0.16, 0.30), (half + 0.14, 0.46),
            (half + 0.30, 0.52), (half + 0.28, 0.66), (half + 0.06, 0.72),
            (half + 0.04, z_top - 0.20), (half + 0.22, z_top - 0.14),
            (half + 0.24, z_top)]
    _revolve_square(comp, SLB, cx, cy, prof, corner_r=0.62, uv_scale=0.42)
    # paving on top
    _flat_square(comp, SLB, cx, cy, half - 0.12, z_top + 0.005, uv_scale=0.5,
                 inset=0.30)
    # formal stair, south face
    _stair(comp, cx, cy - half, z_top, width=5.0, steps=7, facing=-1)
    # secondary stairs east / west / north (shorter)
    for (sx, sy, fx) in ((cx + half, cy, 1), (cx - half, cy, -1), (cx, cy + half, 2)):
        _stair(comp, sx, sy, z_top, width=2.6, steps=5, facing=fx, small=True)
    return comp


def _revolve_square(comp, mat, cx, cy, profile, corner_r=0.6, uv_scale=0.5,
                    cap_top=False):
    """Extrude a (radius, z) profile along a rounded square."""
    n = 88
    rows = []
    arc = 0.0
    uvs = []
    for k, (r, z) in enumerate(profile):
        row = []
        rr = max(r, 1e-4)
        for i in range(n):
            ang = 2 * math.pi * i / n
            rad = _rect_radius(rr, rr, min(corner_r, rr * 0.9), ang)
            row.append(V(cx + math.cos(ang) * rad, cy + math.sin(ang) * rad, z))
        rows.append(row)
        uvs.append([(i * 0.34 * uv_scale, arc * uv_scale) for i in range(n)])
        if k > 0:
            pr = max(profile[k - 1][0], 1e-4)
            arc += abs(profile[k][1] - profile[k - 1][1]) + abs(rr - pr)
    gg = comp.g(mat)
    for k in range(len(rows) - 1):
        a, b = rows[k], rows[k + 1]
        ua, ub = uvs[k], uvs[k + 1]
        for i in range(n):
            i2 = (i + 1) % n
            gg.add_face([a[i], a[i2], b[i2], b[i]],
                        [ua[i], ua[i2], ub[i2], ub[i]])
    # caps
    z_top = profile[-1][1]
    r_top = max(profile[-1][0], 1e-4)
    if cap_top:
        _cap_square(gg, cx, cy, r_top, z_top, up=True)
    z_bt = profile[0][1]
    r_bt = max(profile[0][0], 1e-4)
    _cap_square(gg, cx, cy, r_bt, z_bt, up=False)
    return comp


def _cap_square(gg, cx, cy, r, z, up=True, n=88):
    ctr = V(cx, cy, z)
    ring = []
    for i in range(n):
        ang = 2 * math.pi * i / n
        rad = _rect_radius(r, r, min(0.6, r * 0.9), ang)
        ring.append(V(cx + math.cos(ang) * rad, cy + math.sin(ang) * rad, z))
    for i in range(n):
        i2 = (i + 1) % n
        if up:
            gg.add_face([ctr, ring[i], ring[i2]])
        else:
            gg.add_face([ctr, ring[i2], ring[i]])


def _flat_square(comp, mat, cx, cy, half, z, uv_scale=0.5, inset=0.0):
    n = 88
    gg = comp.g(mat)
    ctr = V(cx, cy, z + 0.02)
    ring, ring2 = [], []
    for i in range(n):
        ang = 2 * math.pi * i / n
        rad = _rect_radius(half, half, 0.55, ang)
        rad2 = _rect_radius(half - inset, half - inset, 0.5, ang)
        ring.append(V(cx + math.cos(ang) * rad, cy + math.sin(ang) * rad, z + 0.02))
        ring2.append(V(cx + math.cos(ang) * rad2, cy + math.sin(ang) * rad2, z + 0.035))
    for i in range(n):
        i2 = (i + 1) % n
        gg.add_face([ring[i], ring[i2], ring2[i2], ring2[i]],
                    [((ring[i].x + ring[i].y) * uv_scale, 0.0),
                     ((ring[i2].x + ring[i2].y) * uv_scale, 0.0),
                     ((ring2[i2].x + ring2[i2].y) * uv_scale, 1.0),
                     ((ring2[i].x + ring2[i].y) * uv_scale, 1.0)])
        gg.add_face([ctr, ring2[i], ring2[i2]],
                    [(0.5, 0.5), (0.5, 0.0), (1.0, 1.0)])
    return comp


def _stair(comp, x, y, z_top, width=4.0, steps=7, facing=-1, small=False):
    """Stone steps. facing: -1 = south(-Y), 1 = east(+X), 2 = north(+Y)."""
    h = z_top + 0.02
    rise = h / steps
    run = (0.52 if not small else 0.44)
    for i in range(steps):
        z = rise * (i + 1)
        d = run * (steps - i)
        w = width * (1.0 + 0.055 * (steps - i - 1))
        if facing == -1:
            c = (x, y - d - run * 0.5, z - rise * 0.5)
            sz = (w, run, rise)
        elif facing == 1:
            c = (x + d + run * 0.5, y, z - rise * 0.5)
            sz = (run, w, rise)
        else:
            c = (x, y + d + run * 0.5, z - rise * 0.5)
            sz = (w, run, rise)
        comp.box(SLB, c, sz, bevel=min(rise, run) * 0.16, bseg=1, uv_scale=0.7)
    # side cheek walls
    for sgn in (-1, 1):
        if facing == -1:
            px = x + sgn * (width * 0.5 + 0.24)
            comp.box(SLB, (px, y - (run * steps) * 0.5 - 0.1, z_top * 0.42),
                     (0.46, run * steps + 0.5, z_top * 0.9),
                     bevel=0.06, bseg=1, uv_scale=0.7)
            comp.box_run(SLB, (px, y - run * steps - 0.3, 0.20),
                         (px, y + 0.1, z_top + 0.30), 0.52, 0.20,
                         bevel=0.04, bseg=1, uv_scale=0.8)
        elif facing == 1:
            py = y + sgn * (width * 0.5 + 0.24)
            comp.box(SLB, (x + (run * steps) * 0.5 + 0.1, py, z_top * 0.42),
                     (run * steps + 0.5, 0.46, z_top * 0.9),
                     bevel=0.06, bseg=1, uv_scale=0.7)
        else:
            py = y + sgn * (width * 0.5 + 0.24)
            comp.box(SLB, (x, py + (run * steps) * 0.5 + 0.1, z_top * 0.42),
                     (0.46, run * steps + 0.5, z_top * 0.9),
                     bevel=0.06, bseg=1, uv_scale=0.7)
    return comp


def build_storey(comp, idx, roof, z0, w, h, bh, detail=1.0):
    """One storey: columns, beams, walls, windows, brackets, veranda."""
    cx, cy = L.PAGODA
    col_r = 0.30 - idx * 0.028
    # column layout: corners + intermediates (deduplicated)
    n_int = max(1, int(round(2 * w / 2.10)) - 1)
    positions, seen = [], set()
    for side in range(4):
        for k in range(n_int + 2):
            t = k / float(n_int + 1)
            u = -w + 2 * w * t
            if side == 0:
                px, py, ang = cx + u, cy - w, 0.0
            elif side == 1:
                px, py, ang = cx + w, cy + u, math.pi / 2
            elif side == 2:
                px, py, ang = cx - u, cy + w, math.pi
            else:
                px, py, ang = cx - w, cy - u, -math.pi / 2
            key = (round(px, 2), round(py, 2))
            if key in seen:
                continue
            seen.add(key)
            positions.append((px, py, ang))
    # corner columns are thicker
    for i, (x, y, ang) in enumerate(positions):
        corner = (abs(abs(x - cx) - w) < 1e-4 and abs(abs(y - cy) - w) < 1e-4)
        r = col_r * (1.18 if corner else 1.0)
        column(comp, x, y, z0, z0 + h, r=r, taper=0.80, seg=14,
               mat=LAQ, base=(idx == 0))
    # ---- walls -----------------------------------------------------------
    z_wall0 = z0 + (0.30 if idx == 0 else 0.12)
    z_wall1 = z0 + h - 0.02
    wall_t = 0.20
    for side in range(4):
        _wall(comp, idx, cx, cy, w, side, z_wall0, z_wall1, wall_t, detail)
    # ---- entablature: nuki beams + architrave ----------------------------
    zb = z0 + h
    for side in range(4):
        if side in (0, 2):
            p0 = (cx - w - 0.14, cy - w if side == 0 else cy + w, zb + 0.10)
            p1 = (cx + w + 0.14, cy - w if side == 0 else cy + w, zb + 0.10)
        else:
            p0 = (cx - w if side == 3 else cx + w, cy - w - 0.14, zb + 0.10)
            p1 = (cx - w if side == 3 else cx + w, cy + w + 0.14, zb + 0.10)
        comp.box_run(LAQ, p0, p1, 0.30, 0.34, bevel=0.03, bseg=1, uv_scale=1.1)
        comp.box_run(LAQ, (p0[0], p0[1], zb + 0.52), (p1[0], p1[1], zb + 0.52),
                     0.24, 0.22, bevel=0.025, bseg=1, uv_scale=1.1)
    # second, inner beam ring (carries the roof)
    wi = w - 0.55
    for side in range(4):
        if side in (0, 2):
            yy = cy - wi if side == 0 else cy + wi
            comp.box_run(LQD, (cx - wi, yy, zb + 0.30), (cx + wi, yy, zb + 0.30),
                         0.26, 0.30, bevel=0.03, bseg=1, uv_scale=1.1)
        else:
            xx = cx - wi if side == 3 else cx + wi
            comp.box_run(LQD, (xx, cy - wi, zb + 0.30), (xx, cy + wi, zb + 0.30),
                         0.26, 0.30, bevel=0.03, bseg=1, uv_scale=1.1)
    # ---- bracket sets ----------------------------------------------------
    bsc = 1.0 - idx * 0.11
    for i, (x, y, ang) in enumerate(positions):
        corner = (abs(abs(x - cx) - w) < 1e-4 and abs(abs(y - cy) - w) < 1e-4)
        if not corner and (i % 2 == 1) and n_int > 2:
            continue
        out = 0.10
        ox = (x - cx)
        oy = (y - cy)
        ln = max(abs(ox), abs(oy)) + 1e-6
        bx = x + (ox / ln) * out * (1.0 if max(abs(ox), abs(oy)) == abs(ox) else 0.0)
        by = y + (oy / ln) * out * (1.0 if max(abs(ox), abs(oy)) == abs(oy) else 0.0)
        tokyo_bracket(comp, bx, by, zb + 0.62, sc=bsc, along=ang, corner=corner)
    # corner brackets reach diagonally toward the roof corners
    for k in range(4):
        ang = math.pi / 4 + k * math.pi / 2
        x = cx + math.cos(ang) * w
        y = cy + math.sin(ang) * w
        comp.box_run(LAQ, (x, y, zb + 0.70),
                     (cx + math.cos(ang) * (w + 1.15 * bsc),
                      cy + math.sin(ang) * (w + 1.15 * bsc), zb + 1.05 * bsc),
                     0.20, 0.18, bevel=0.03, bseg=1, uv_scale=1.4)
    # ---- veranda + railing (ground floor) / small balustrade (2nd) -------
    if idx == 0:
        rv = w + 1.85
        pts = []
        per = [(-rv, -rv), (rv, -rv), (rv, rv), (-rv, rv), (-rv, -rv)]
        poly = [V(cx + px, cy + py, 0) for (px, py) in per]
        # tile the veranda floor
        _veranda_floor(comp, cx, cy, rv, z0 + 0.02)
        # railing, with a gap on the south (front) where the stair lands
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            if i == 0:      # south side: leave the stair opening
                m_ = (a + b) * 0.5
                seg1a, seg1b = a, V(m_.x - 2.9, a.y, 0)
                seg2a, seg2b = V(m_.x + 2.9, a.y, 0), b
                railing(comp, LAQ, [(seg1a.x, seg1a.y), (seg1b.x, seg1b.y)],
                        z0 + 0.02, h=0.92)
                railing(comp, LAQ, [(seg2a.x, seg2a.y), (seg2b.x, seg2b.y)],
                        z0 + 0.02, h=0.92)
                # newel posts flanking the entrance
                for sgn in (-1, 1):
                    comp.box(LAQ, (m_.x + sgn * 3.05, a.y, z0 + 0.62),
                             (0.20, 0.20, 1.24), bevel=0.03, bseg=1, uv_scale=2.0)
                    comp.sphere(GLD, (m_.x + sgn * 3.05, a.y, z0 + 1.32), 0.115,
                                seg=10, ring=7)
                continue
            railing(comp, LAQ, [(a.x, a.y), (b.x, b.y)], z0 + 0.02, h=0.92)
        # corner roofless turret posts? (omitted) - add kungfu arms on posts
    elif idx == 1:
        rv = w + 0.95
        per = [(-rv, -rv), (rv, -rv), (rv, rv), (-rv, rv), (-rv, -rv)]
        for i in range(len(per) - 1):
            a = V(cx + per[i][0], cy + per[i][1], 0)
            b = V(cx + per[i + 1][0], cy + per[i + 1][1], 0)
            railing(comp, LAQ, [(a.x, a.y), (b.x, b.y)], z0 + 0.02, h=0.66)
        _veranda_floor(comp, cx, cy, rv, z0 + 0.015, thin=True)
    return comp


def _veranda_floor(comp, cx, cy, half, z, thin=False):
    n = 64
    gg = comp.g(SLB)
    inner = half - 0.0
    ctr_ring, out_ring = [], []
    for i in range(n):
        ang = 2 * math.pi * i / n
        r1 = _rect_radius(half, half, 0.5, ang)
        r2 = _rect_radius(half - (1.85 if not thin else 0.9), half - (1.85 if not thin else 0.9), 0.4, ang)
        ctr_ring.append(V(cx + math.cos(ang) * r2, cy + math.sin(ang) * r2, z + 0.03))
        out_ring.append(V(cx + math.cos(ang) * r1, cy + math.sin(ang) * r1, z))
    for i in range(n):
        i2 = (i + 1) % n
        gg.add_face([out_ring[i], out_ring[i2], ctr_ring[i2], ctr_ring[i]],
                    [((out_ring[i].x + out_ring[i].y) * 0.5, 0.0),
                     ((out_ring[i2].x + out_ring[i2].y) * 0.5, 0.0),
                     ((ctr_ring[i2].x + ctr_ring[i2].y) * 0.5, 1.0),
                     ((ctr_ring[i].x + ctr_ring[i].y) * 0.5, 1.0)])
    # edge fascia
    gf = comp.g(WODK)
    for i in range(n):
        i2 = (i + 1) % n
        gf.add_face([out_ring[i], out_ring[i2],
                     out_ring[i2] + V(0, 0, -0.30), out_ring[i] + V(0, 0, -0.30)],
                    [((out_ring[i].x + out_ring[i].y) * 0.4, 0.0),
                     ((out_ring[i2].x + out_ring[i2].y) * 0.4, 0.0),
                     ((out_ring[i2].x + out_ring[i2].y) * 0.4, 0.4),
                     ((out_ring[i].x + out_ring[i].y) * 0.4, 0.4)])
    return comp


def _wall(comp, idx, cx, cy, w, side, z0, z1, t, detail):
    """Plaster wall panel with lattice window / door openings."""
    if side == 0:
        x0, y0 = cx - w + 0.10, cy - w + 0.12
        x1, y1 = cx + w - 0.10, cy - w + 0.12
        face = 'Y'
        sgn = -1
    elif side == 2:
        x0, y0 = cx - w + 0.10, cy + w - 0.12
        x1, y1 = cx + w - 0.10, cy + w - 0.12
        face = 'Y'
        sgn = 1
    elif side == 1:
        x0, y0 = cx + w - 0.12, cy - w + 0.10
        x1, y1 = cx + w - 0.12, cy + w - 0.10
        face = 'X'
        sgn = 1
    else:
        x0, y0 = cx - w + 0.12, cy - w + 0.10
        x1, y1 = cx - w + 0.12, cy + w - 0.10
        face = 'X'
        sgn = -1
    length = math.hypot(x1 - x0, y1 - y0)
    ang = math.atan2(y1 - y0, x1 - x0)

    # openings: ground floor front gets a door, other faces get windows
    openings = []
    if idx == 0:
        if side == 0:
            openings.append((0.5, 0.02, 2.95, 'door'))
        else:
            openings.append((0.32, 1.15, 1.55, 'win'))
            openings.append((0.68, 1.15, 1.55, 'win'))
    elif idx == 1:
        openings.append((0.5, 1.00, 1.45, 'win'))
    else:
        openings.append((0.5, 0.85, 1.05, 'win'))

    segs = _span_split(length, openings)
    for (s0, s1) in segs:
        a = _along(x0, y0, x1, y1, s0)
        b = _along(x0, y0, x1, y1, s1)
        ln = math.hypot(b[0] - a[0], b[1] - a[1])
        if ln < 0.05:
            continue
        mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
        mm = Matrix.Translation(V(mx, my, (z0 + z1) * 0.5)) @ \
            Matrix.Rotation(ang, 4, 'Z')
        comp.box_xform(PLA, (0, 0, 0), (ln, t, z1 - z0), mm, bevel=0.025,
                       bseg=1, uv_scale=0.5)
    for (tc, zc, hh, kind) in openings:
        c = _along(x0, y0, x1, y1, tc)
        zmid = z0 + zc + (hh * 0.5)
        # sill / lintel boards
        comp.box_run(WODK, (c[0], c[1], z0 + zc - 0.06), (c[0], c[1], z0 + zc - 0.06),
                     0.02, 0.02, bevel=0.005, uv_scale=2.0)
        if kind == 'door':
            # open doorway: dark interior + lattice doors half open
            comp.box_run(WODK, (c[0], c[1], zmid), (c[0], c[1], zmid),
                         t * 0.4, hh, bevel=0.01, uv_scale=1.2)
            dw = 1.20
            for sgn in (-1, 1):
                px = c[0] + (dw * 0.5 + 0.02) * sgn * (1.0 if face == 'Y' else 0.0)
                py = c[1] + (dw * 0.5 + 0.02) * sgn * (1.0 if face == 'X' else 0.0)
                lattice_panel(comp, LAQ, px, py, z0 + 0.10, dw, hh - 0.30,
                              bars_x=5, bars_y=9, face=face)
            # lintel above the door
            if face == 'Y':
                comp.box_run(WODK, (c[0] - 1.75, c[1], z0 + zc + hh + 0.06),
                             (c[0] + 1.75, c[1], z0 + zc + hh + 0.06), 0.34, 0.26,
                             bevel=0.03, uv_scale=1.2)
            else:
                comp.box_run(WODK, (c[0], c[1] - 1.75, z0 + zc + hh + 0.06),
                             (c[0], c[1] + 1.75, z0 + zc + hh + 0.06), 0.34, 0.26,
                             bevel=0.03, uv_scale=1.2)
        else:
            ww = 1.30
            if face == 'Y':
                lattice_panel(comp, LAQ, c[0], c[1], z0 + zc, ww, hh,
                              bars_x=6, bars_y=7, face='Y')
                comp.box_run(WODK, (c[0] - ww * 0.5 - 0.10, c[1], z0 + zc - 0.10),
                             (c[0] + ww * 0.5 + 0.10, c[1], z0 + zc - 0.10),
                             0.30, 0.14, bevel=0.02, uv_scale=1.6)
                comp.box_run(WODK, (c[0] - ww * 0.5 - 0.10, c[1], z0 + zc + hh + 0.07),
                             (c[0] + ww * 0.5 + 0.10, c[1], z0 + zc + hh + 0.07),
                             0.30, 0.14, bevel=0.02, uv_scale=1.6)
            else:
                lattice_panel(comp, LAQ, c[0], c[1], z0 + zc, ww, hh,
                              bars_x=6, bars_y=7, face='X')
                comp.box_run(WODK, (c[0], c[1] - ww * 0.5 - 0.10, z0 + zc - 0.10),
                             (c[0], c[1] + ww * 0.5 + 0.10, z0 + zc - 0.10),
                             0.30, 0.14, bevel=0.02, uv_scale=1.6)
    return comp


def _along(x0, y0, x1, y1, t):
    return (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)


def _span_split(length, openings):
    """Split a wall run into solid spans around fractional openings."""
    spans = []
    cur = 0.0
    for (tc, zc, hh, kind) in sorted(openings):
        hw = (1.45 if kind == 'door' else 1.55) / max(length, 1e-6)
        o0, o1 = max(0.0, tc - hw * 0.5), min(1.0, tc + hw * 0.5)
        if o0 > cur:
            spans.append((cur, o0))
        cur = o1
    if cur < 1.0:
        spans.append((cur, 1.0))
    return spans


def build_finial(comp, cx, cy, top_roof):
    """The sōrin (相輪): mast, base collar, water-flame, nine rings, jewel."""
    z0 = top_roof.zr + 0.30
    H = 7.95
    # mast
    comp.cyl(GLD, (cx, cy, z0 - 0.55), (cx, cy, z0 + H), 0.125, 0.085, seg=12)
    # base collar on the ridge
    comp.cyl(BRZ, (cx, cy, z0 - 0.72), (cx, cy, z0 - 0.20), 0.46, 0.34, seg=14)
    comp.cyl(BRZ, (cx, cy, z0 - 0.24), (cx, cy, z0 + 0.10), 0.30, 0.24, seg=14)
    # 水煙 suien: flared tube with a wavy flame crown
    prof = [(0.30, 0.00), (0.56, 0.30), (0.72, 0.70), (0.76, 1.10),
            (0.66, 1.42), (0.74, 1.56), (0.60, 1.70), (0.68, 1.84)]
    comp.revolve(GLD, [(r, z0 + 0.10 + z) for (r, z) in prof], seg=24,
                 uv_scale=1.1, closed=False,
                 radius_fn=lambda a, r, z: r * (1.0 + 0.11 * math.sin(a * 6.0)))
    # 九輪 kurin: nine rings, tapering upward
    nz = 9
    z_ring0 = z0 + 2.30
    span = 3.45
    r0 = 0.78
    for i in range(nz):
        t = i / float(nz - 1)
        z = z_ring0 + t * span
        r = r0 * (1.0 - 0.60 * t)
        comp.torus(GLD, (cx, cy, z), r, r * 0.20, n=24, m=8, uv_scale=1.2)
        comp.cyl(GLD, (cx, cy, z - r * 0.20), (cx, cy, z + r * 0.20),
                 r * 0.52, r * 0.52, seg=14)
    # 龍車 ryūsha: two fish-horn fins above the rings
    zf = z_ring0 + span + 0.28
    for sgn in (-1, 1):
        x = cx + sgn * 0.52
        comp.box(GLD, (x, cy, zf), (0.10, 0.78, 0.92), bevel=0.06, bseg=2,
                 uv_scale=1.6)
        comp.cyl(GLD, (x, cy, zf + 0.40), (x, cy, zf + 0.92), 0.10, 0.035, seg=8)
    # 宝珠 hōju: flame jewel
    jewel = [(0.00, 0.00), (0.24, 0.14), (0.36, 0.42), (0.33, 0.78),
             (0.21, 1.10), (0.09, 1.36), (0.0, 1.50)]
    comp.revolve(GLD, [(r, zf + 0.52 + z) for (r, z) in jewel], seg=18,
                 uv_scale=1.3, closed=False)
    return zf + 0.52 + 1.50


def _pagoda_colors(obj):
    """Vertex colours: weathering, dust at the base, lacquer wear."""
    def fn(x, y, z, nx, ny, nz):
        cx, cy = L.PAGODA
        h = max(0.0, z)
        base = 1.0
        # dust / rain streaking low on the structure
        lowdust = U.smoothstep(9.0, 0.5, h) * 0.18
        streak = U.pnoise(x * 3.1 + 20.0, y * 3.1 - 11.0, seed=71)
        streak = U.clamp((streak - 0.55) * 2.2, 0, 1) * U.smoothstep(14.0, 2.0, h)
        # moss on north-facing, upward and damp surfaces
        damp = U.smoothstep(0.05, 0.55, U.fbm3(x * 0.55, y * 0.55, z * 0.75, 3, seed=131))
        moss = U.clamp((max(0.0, nz) * 0.5 + damp * 0.75) * U.smoothstep(11.0, 1.0, h), 0, 1) * 0.55
        r = base - lowdust - streak * 0.16
        g = base - lowdust * 0.95 - streak * 0.15
        b = base - lowdust * 0.85 - streak * 0.14
        r = r * (1 - moss * 0.78) + 0.075 * moss
        g = g * (1 - moss * 0.66) + 0.215 * moss
        b = b * (1 - moss * 0.80) + 0.055 * moss
        # gentle ambient-occlusion darkening deep inside the eaves
        rr = max(abs(x - cx), abs(y - cy))
        return (U.clamp(r, 0.2, 1.2), U.clamp(g, 0.2, 1.2), U.clamp(b, 0.2, 1.2))
    return U.set_vertex_colors(obj, fn)


def _t_at_radius(roof, radius):
    """Roof surface parameter t where the plan half-extent equals `radius`."""
    lo, hi = roof.t0, 1.0
    for _ in range(40):
        mid = (lo + hi) * 0.5
        a, b = roof._ab(mid)
        if a > radius:
            hi = mid
        else:
            lo = mid
    return (lo + hi) * 0.5


def chidori_hafu(comp, cx, cy, roof, z=None, facing=0):
    """White triangular gable ornament (千鳥破風) on a roof face."""
    if z is None:
        z = roof.ze + (roof.zr - roof.zr) * 0 + (roof.zr - roof.ze) * 0.62
    y = cy - (roof.R * 0.66) if facing == 0 else cy
    tri = [V(cx - 1.55, y, z - 0.05), V(cx + 1.55, y, z - 0.05), V(cx, y, z + 1.25)]
    comp.poly(PLA, tri, double=True)
    back = [V(p[0], p[1] + 0.14, p[2]) for p in tri][::-1]
    comp.poly(PLA, back, double=True)
    for i in range(3):
        a = tri[i]
        b = tri[(i + 1) % 3]
        comp.box_run(PLA, (a.x, a.y, a.z), (b.x, b.y, b.z), 0.20, 0.16,
                     bevel=0.03, uv_scale=1.6)
    # small gold chidori bird crest
    comp.sphere(GLD, (cx, y - 0.10, z + 1.30), 0.14, seg=10, ring=7)
    return comp
