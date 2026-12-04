"""The five-storey pagoda (go-no-to), assembled in the order a carpenter builds.

stone platform (rocks.pad_platforms) -> mokoshi skirt storey -> per storey:
columns with entasis, sill panels, lattice windows, head beams -> bracket sets
(tokyo) that carry the deep eaves -> roof shells plated with individual tile
courses and swept corners -> hip ridges, ridge cap, eave-end discs, rafters ->
sorin finial with nine rings, water flame, dew basin and phoenix.

Roof geometry is the make-or-break piece: a square frustum whose profile is
concave (steep at the ridge, shallow at the eave) with corners that lift.  Each
storey's base is solved from the roof surface below it, so nothing floats.
"""
import math
import numpy as np
import bpy
from mathutils import Vector

from . import geo, layout as LY
from .noise import TAU, smoothstep

C = LY.PAGODA_C
Z0 = LY.TIER2_H                       # world z of the storey-1 floor
MO_Z = LY.TIER1_H - Z0                # mokoshi floor, relative to storey 1

H = [4.30, 3.55, 3.15, 2.80, 2.55]    # body height
W = [4.55, 3.85, 3.25, 2.70, 2.20]    # half-width of wall face
OV = [4.05, 3.40, 2.85, 2.30, 1.78]   # eave overhang past the wall
RISE = [2.90, 2.45, 2.05, 1.70, 1.40]  # springing -> ridge
DROOP = [0.95, 0.80, 0.66, 0.55, 0.45]  # springing -> knee (lowest point)
LIFT = [0.98, 0.80, 0.64, 0.50, 0.38]  # corner upturn
TIP_UP = [0.40, 0.34, 0.28, 0.23, 0.19]   # eave tip above the knee
CR = [0.315, 0.265, 0.225, 0.190, 0.160]
QROOF = 1.62                          # concavity of the upper roof face
U_KNEE = 0.34                         # where the eave curve bottoms out
SPRING = 0.92                         # bracket height: beam top -> roof springing
TOPK = 0.22                           # plateau half-width as a fraction of wall width

MO_W, MO_H, MO_OV, MO_RISE, MO_DROOP, MO_LIFT, MO_CR = 5.72, 2.58, 2.62, 1.85, 0.72, 0.72, 0.275
MO_SPRING = 0.86
TILE_W = 0.365
NU = 9


def _prof_z(u, zk, ztip, ztop, q, uk):
    """Eave profile: from the ridge it drops and flattens at the knee, then the
    tip curls back up - the silhouette that makes a Japanese roof read."""
    u = np.asarray(u, dtype=np.float64)
    lo = zk + (ztip - zk) * np.maximum((uk - u) / uk, 0.0) ** 2.0
    hi = zk + (ztop - zk) * np.clip((u - uk) / (1.0 - uk), 0.0, 1.0) ** q
    return np.where(u <= uk, lo, hi)


YBASE = [0.0]
YSRING = []
YRIDGE = []
WBOT = []
WTOP = []
for i in range(5):
    wb = W[i] + OV[i]
    wt = max(0.62, W[i] * TOPK)
    yring = YBASE[i] + H[i] + SPRING
    WBOT.append(wb)
    WTOP.append(wt)
    YSRING.append(yring)
    YRIDGE.append(yring + RISE[i])
    if i < 4:
        # elevation of the roof surface directly above the next storey's wall
        u = (wb - W[i + 1]) / max(1e-6, wb - wt)
        z = _prof_z(u, yring - DROOP[i], yring - DROOP[i] + TIP_UP[i], yring + RISE[i],
                    QROOF, U_KNEE)
        YBASE.append(float(z) + 0.16)
YOVRING = MO_Z + MO_H + MO_SPRING  # skirt roof springing

ROOF_CFG = [(YSRING[i], WBOT[i], WTOP[i], RISE[i], DROOP[i], LIFT[i]) for i in range(5)]
ROOF_CFG.append((YOVRING, MO_W + MO_OV, MO_W * 0.55, MO_RISE, MO_DROOP, MO_LIFT))


# ------------------------------------------------------------------ the roof
class Roof:
    """Swept, upturned square-pyramid roof with a Japanese eave profile."""

    def __init__(self, zb, w_bot, w_top, rise, droop, lift, q=QROOF, uk=U_KNEE,
                 tip_up=0.45, cpow=3.3, flare=0.030, thick=0.20):
        self.zb, self.w_bot, self.w_top = zb, w_bot, w_top
        self.rise, self.droop, self.lift = rise, droop, lift
        self.q, self.uk, self.tip_up = q, uk, tip_up
        self.cpow, self.flare, self.thick = cpow, flare, thick

    # ---- parameterisation -------------------------------------------------
    def cornerness(self, th):
        return ((1.0 + np.cos(4.0 * (np.asarray(th) - np.pi / 4.0))) * 0.5) ** self.cpow

    def r_boundary(self, th, u):
        wl = self.w_bot + (self.w_top - self.w_bot) * np.asarray(u, dtype=np.float64)
        cn = self.cornerness(th)
        fl = 1.0 + self.flare * cn * (1.0 - np.clip(u, 0, 1)) ** 2.0
        c = np.maximum(np.abs(np.cos(th)), np.abs(np.sin(th)))
        return wl / np.maximum(c, 1e-4) * fl

    def z_of_u(self, u):
        zk = self.zb - self.droop
        return _prof_z(u, zk, zk + self.tip_up, self.zb + self.rise, self.q, self.uk)

    def point(self, u, th):
        u = np.asarray(u, dtype=np.float64)
        th = np.asarray(th, dtype=np.float64)
        uc = np.clip(u, 0.0, 1.0)
        R = self.r_boundary(th, u)
        x = C[0] + R * np.cos(th)
        y = C[1] + R * np.sin(th)
        cn = self.cornerness(th)
        z = self.z_of_u(np.maximum(u, 0.0)) + self.lift * cn * (1.0 - uc) ** 1.30
        return np.stack([x, y, z], -1)

    def u_of_r(self, r, th=0.0):
        c = max(abs(math.cos(th)), abs(math.sin(th)))
        return float(np.clip((self.w_bot - r * c) / max(1e-6, self.w_bot - self.w_top), -0.05, 1.0))

    def surface_z(self, r, th):
        return float(self.z_of_u(self.u_of_r(r, th))) + \
            self.lift * float(self.cornerness(th)) * (1.0 - np.clip(self.u_of_r(r, th), 0, 1)) ** 1.30

    def soffit_z(self, r, th):
        return self.surface_z(r, th) - self.thick

    # ---- mesh pieces ------------------------------------------------------
    def eave_angles(self, spacing=TILE_W, dense=5000):
        th = np.linspace(0, TAU, dense, endpoint=False)
        R = self.r_boundary(th, 0.0)
        P = np.stack([R * np.cos(th), R * np.sin(th)], 1)
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        total = float(seg.sum())
        n = max(28, int(round(total / spacing)))
        cs = np.concatenate([[0.0], np.cumsum(seg)])
        ts = (np.arange(n) + 0.5) / n * total
        k = np.clip(np.searchsorted(cs, ts, side='right') - 1, 0, len(seg) - 1)
        out = np.empty(n)
        for i, kk in enumerate(k):
            f = (ts[i] - cs[kk]) / max(1e-9, seg[kk])
            a = th[kk]
            b = th[(kk + 1) % dense]
            d = (b - a + np.pi) % TAU - np.pi
            out[i] = (a + d * f) % TAU
        return np.sort(out)

    def tile_courses(self, mat, name, nu=NU, crown=0.030, gap=0.88):
        ths = self.eave_angles(TILE_W)
        n = len(ths)
        us = np.linspace(0.0, 1.0, NU)
        us[0] = -0.045
        prof = np.zeros(NU)
        prev = None
        for i, u in enumerate(us):
            p = self.point(u, 0.0)
            if prev is not None:
                prof[i] = prof[i - 1] + float(np.linalg.norm(p - prev))
            prev = p
        V = []
        U = []
        F = []
        for j in range(n):
            tprev = ths[j - 1] - (TAU if j == 0 else 0.0)
            tnext = ths[(j + 1) % n] + (TAU if j == n - 1 else 0.0)
            tm = ths[j]
            half = (tnext - tprev) * 0.5 * gap
            i0 = len(V)
            for k, u in enumerate(us):
                cw = crown * (1.0 - abs(k - (NU - 1) * 0.5) / ((NU - 1) * 0.60))
                for si, ang in enumerate((tm - half, tm, tm + half)):
                    p = self.point(u, ang)
                    V.append([p[0], p[1], p[2] + (cw if si == 1 else cw * 0.3)])
                    U.append([(j + si * 0.5) * TILE_W, prof[k]])
            for k in range(NU - 1):
                a = i0 + k * 3
                F.append([a, a + 1, a + 4, a + 3])
                F.append([a + 1, a + 2, a + 5, a + 4])
        # flat plateau fill so the frustum top is not an open hole
        i0 = len(V)
        V.append([C[0], C[1], float(self.z_of_u(1.0)) + 0.02])
        U.append([0.0, prof[-1]])
        for si, ang in enumerate((ths[0] - 0.0, ths[0], ths[0])):
            pass
        for j in range(n):
            a = j
            b = (j + 1) % n
            pa = self.point(1.0, ths[a])
            pb = self.point(1.0, ths[b])
            ia = len(V)
            V.append([pa[0], pa[1], pa[2] + 0.02])
            U.append([(a + 0.5) * TILE_W, prof[-1]])
            ib = len(V)
            V.append([pb[0], pb[1], pb[2] + 0.02])
            U.append([(b + 0.5) * TILE_W, prof[-1]])
            F.append([i0, ia, ib])
        me = geo._mesh_from_polys(name, np.array(V), F)
        geo.set_uv(me, np.array(U))
        ob = geo.new_object(name, me)
        geo.set_material(ob, mat)
        geo.recalc_normals(ob)
        geo.smooth_all(ob)
        return ob

    def shell(self, mat, name, nu=8, nth=4, thick=0.19):
        """Dark underlay, its underside, and the eave fascia band."""
        n_ang = int(len(self.eave_angles(TILE_W / nth))) + 1
        th = np.linspace(0, TAU, n_ang, endpoint=False)
        thc = np.concatenate([th, th[:1]])
        us = np.linspace(-0.045, 1.0, nu)
        objs = []
        for tag, off, uu in (('out', -0.045, us), ('in', -0.045 - thick, us[::-1])):
            V = []
            UV = []
            for i, u in enumerate(uu):
                for a in thc:
                    p = self.point(u, a)
                    V.append([p[0], p[1], p[2] + off])
                    UV.append([a * self.w_bot * 0.3, u * 3.2])
            F = []
            m = len(thc)
            for i in range(len(uu) - 1):
                for k in range(m - 1):
                    a = i * m + k
                    F.append([a, a + 1, a + m + 1, a + m])
            me = geo._mesh_from_polys(name + '.' + tag, np.array(V), F)
            geo.set_uv(me, np.array(UV))
            ob = geo.new_object(name + '.' + tag, me)
            geo.set_material(ob, mat)
            geo.recalc_normals(ob)
            geo.smooth_all(ob)
            objs.append(ob)
        V = []
        UV = []
        for a in th:
            p = self.point(-0.045, a)
            V.append([p[0], p[1], p[2] - 0.045])
            UV.append([a * self.w_bot * 0.3, 0.0])
            V.append([p[0], p[1], p[2] - 0.045 - thick])
            UV.append([a * self.w_bot * 0.3, 0.3])
        m = len(th)
        F = []
        for k in range(m):
            k2 = (k + 1) % m
            F.append([2 * k, 2 * k + 1, 2 * k2 + 1, 2 * k2])
        me = geo._mesh_from_polys(name + '.fascia', np.array(V), F)
        geo.set_uv(me, np.array(UV))
        ob = geo.new_object(name + '.fascia', me)
        geo.set_material(ob, mat)
        geo.recalc_normals(ob)
        objs.append(ob)
        return objs

    def eave_discs(self, mat, name, r=0.15, step=1.0):
        parts = []
        for a in self.eave_angles(TILE_W * step):
            p = self.point(-0.055, a)
            p2 = self.point(0.10, a)
            d = p2 - p
            n = np.array([d[0], d[1], max(0.25, d[2]) * 1.9])
            n = n / max(1e-6, np.linalg.norm(n))
            eul = Vector(tuple(n)).to_track_quat('Z', 'Y').to_euler()
            disc = geo.cylinder('disc', r, r * 0.93, 0.06, segs=9, mat=mat, coll=None, cz=0.0)
            geo.transform(disc, loc=(p[0] - n[0] * 0.03, p[1] - n[1] * 0.03, p[2] - n[2] * 0.03),
                          rot=eul)
            geo.xform_mesh(disc)
            parts.append(disc)
        return geo.join(parts, name) if parts else None

    def hips(self, mat, name):
        out = []
        for k in range(4):
            a = np.pi / 4 + k * np.pi / 2
            us = np.linspace(-0.05, 1.0, 26)
            pts = []
            for u in us:
                p = self.point(u, a)
                pts.append([p[0], p[1], p[2] + 0.115])
            out.append(geo.tube(name, np.array(pts), 0.10, segs=8, mat=mat, coll=None,
                                uv_scale=1.4))
        return out

    def ridge(self, mat, name):
        zt = float(self.z_of_u(1.0)) + 0.03
        L = self.w_top * 2.0 + 0.55
        parts = [geo.box(name, L, 0.44, 0.30, mat=mat, coll=None, cx=C[0], cy=C[1],
                         cz=zt + 0.11, uv_scale=1.1)]
        cap = geo.cylinder(name + '.cap', 0.15, 0.15, L, segs=10, mat=mat, coll=None, cz=0.0)
        geo.transform(cap, loc=(C[0], C[1], zt + 0.26), rot=(0, math.pi / 2, 0))
        geo.xform_mesh(cap)
        parts.append(cap)
        for sgn in (-1, 1):
            ex = C[0] + sgn * (L / 2 + 0.02)
            for i in range(4):
                blk = geo.box(name + '.end', 0.20, 0.46 - i * 0.07, 0.18, mat=mat, coll=None,
                              cz=0.0, uv_scale=1.2)
                geo.transform(blk, loc=(ex, C[1], zt + 0.16 + i * 0.17), rot=(0, -sgn * 0.22, 0))
                geo.xform_mesh(blk)
                parts.append(blk)
            fin = geo.cylinder(name + '.endcap', 0.16, 0.13, 0.20, segs=10, mat=mat, coll=None,
                               cz=0.0)
            geo.transform(fin, loc=(ex, C[1], zt + 0.28))
            geo.xform_mesh(fin)
            parts.append(fin)
        return parts

    def rafters(self, mat, name, spacing=0.46, proj=0.70, y0=-0.11):
        specs = []
        for a in self.eave_angles(spacing):
            p0 = self.point(-0.02, a)
            p1 = self.point(0.24, a)
            d = p1 - p0
            ang = math.atan2(d[1], d[0])
            pitch = math.atan2(d[2], max(1e-6, math.hypot(d[0], d[1])))
            c = p0 + d * 0.18
            specs.append(((c[0], c[1], c[2] + y0), (proj, 0.10, 0.16), (0, -pitch, ang)))
        return geo.multi_box(name, specs, mat=mat, uv_scale=1.6)


TIPUP_CFG = list(TIP_UP) + [0.46]


def roof_for(idx):
    return Roof(*ROOF_CFG[idx], tip_up=TIPUP_CFG[idx])


def roof_at(idx):
    return roof_for(idx)


# ---------------------------------------------------------- storey structures
def _column_positions(w, nint):
    pos = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            pos.append((sx * w, sy * w, True))
    for side in range(4):
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        for k in range(1, nint + 1):
            t = k / (nint + 1) * 2 - 1
            p = d * w + nrm * t * w
            pos.append((p[0], p[1], False))
    return pos


def _lath_columns(pos, w, ybot, h, cr, mat, name, segs=10):
    """Round columns with entasis, as small lathes."""
    parts = []
    for (px, py, corner) in pos:
        r = cr * (1.16 if corner else 1.0)
        prof = [(0.0, 0.0), (r * 1.12, 0.0), (r * 1.05, h * 0.09), (r * 0.99, h * 0.40),
                (r * 0.92, h * 0.72), (r * 0.855, h * 0.92), (r * 0.815, h), (0.0, h)]
        parts.append(geo.revolve(name, prof, segs=segs, mat=mat, coll=None, uv_scale=0.9,
                                 cap=True, cx=C[0] + px, cy=C[1] + py, cz=ybot))
    return parts


def _beam_frame(w, z, depth, height, mat, name):
    specs = []
    for side in range(4):
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        c = np.array([C[0], C[1]]) + d * w
        ang = math.atan2(d[1], d[0])
        L = 2 * (w + depth * 0.55)
        specs.append(((c[0], c[1], z + height / 2), (L, depth, height), (0, 0, ang)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            specs.append(((C[0] + sx * w, C[1] + sy * w, z + height / 2),
                          (depth * 1.2, depth * 1.2, height * 1.03), (0, 0, 0)))
    return geo.multi_box(name, specs, mat=mat, uv_scale=1.0)


def _face_edges(w, nint):
    e = [-w]
    for k in range(nint):
        e.append(-w + (k + 1) * 2 * w / (nint + 1))
    e.append(w)
    return e


def wall_bays(w, y, h, nint, sill=1.0, win_h=None, entrance=None, ent_w=2.6,
              base_drop=0.45, recess=0.11):
    """Returns (wall_specs, paper_specs) for one storey's four faces."""
    if win_h is None:
        win_h = min(1.55, h - sill - 0.95)
    walls = []
    papers = []
    for side in range(4):
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        ang = math.atan2(d[1], d[0])
        ed = _face_edges(w, nint)
        last = len(ed) - 2
        for bi in range(len(ed) - 1):
            c0, c1 = ed[bi], ed[bi + 1]
            # inset only where a neighbouring bay shares the bay line. Inset at
            # the ends too and the plaster stops 0.17 m short of every corner,
            # leaving a slot you can see straight through into the frame.
            lo = c0 + (0.0 if bi == 0 else 0.17)
            hi = c1 - (0.0 if bi == last else 0.17)
            mid = (lo + hi) / 2
            bw = hi - lo
            if bw < 0.3:
                continue
            base = np.array([C[0], C[1]]) + d * w + nrm * mid
            is_ent = (entrance is not None and side == entrance and
                      (len(ed) - 1) // 2 == bi)
            if is_ent:
                # doorway: jambs + lintel, opening left empty
                walls.append(((base[0], base[1], y - base_drop + (h * 0.90) / 2),
                              (bw, 0.22, h * 0.90), (0, 0, ang)))
                continue
            walls.append(((base[0], base[1], y - base_drop + (sill + base_drop) / 2),
                          (bw, 0.21, sill + base_drop), (0, 0, ang)))
            z1 = y + sill + win_h
            z2 = y + h - 0.26
            if z2 - z1 > 0.05:
                walls.append(((base[0], base[1], (z1 + z2) / 2), (bw, 0.21, z2 - z1), (0, 0, ang)))
            pz = (y + sill + z1) / 2
            papers.append(((base[0] - d[0] * recess, base[1] - d[1] * recess, pz),
                           (bw - 0.04, 0.045, win_h - 0.02), (0, 0, ang)))
    return walls, papers


def lattice_bars(mat, name, w, y, h, nint, sill, win_h, entrance=None, bar=0.030,
                 pitch_v=0.145, pitch_h=0.245, out_side=1.0):
    """Jumushi-goshi lattice: vertical bars plus a few horizontals, per window."""
    specs = []
    for side in range(4):
        if entrance is not None and side == entrance:
            continue
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        ang = math.atan2(d[1], d[0])
        ed = _face_edges(w, nint)
        for bi in range(len(ed) - 1):
            mid = (ed[bi] + ed[bi + 1]) / 2
            bw = (ed[bi + 1] - ed[bi]) - 0.34
            if bw < 0.3:
                continue
            base = np.array([C[0], C[1]]) + d * (w + 0.02 * out_side) + nrm * mid
            nv = max(3, int(bw / pitch_v))
            for k in range(nv + 1):
                t = k / nv - 0.5
                p = base + nrm * t * (bw - 0.05)
                specs.append(((p[0], p[1], y + sill + win_h / 2),
                              (bar, bar, win_h - 0.03), (0, 0, ang)))
            nh = max(2, int(win_h / pitch_h))
            for k in range(1, nh):
                zz = y + sill + win_h * k / nh
                specs.append(((base[0], base[1], zz), (bw - 0.03, bar * 0.85, bar * 0.85),
                              (0, 0, ang)))
            # window frame
            for (off, sz) in ((0.0, (bw, 0.075, 0.085)),):
                specs.append(((base[0], base[1], y + sill - 0.03), sz, (0, 0, ang)))
                specs.append(((base[0], base[1], y + sill + win_h + 0.03), sz, (0, 0, ang)))
            for sgn in (-1, 1):
                p = base + nrm * sgn * (bw / 2 - 0.03)
                specs.append(((p[0], p[1], y + sill + win_h / 2),
                              (0.075, 0.075, win_h + 0.14), (0, 0, ang)))
    return geo.multi_box(name, specs, mat=mat, uv_scale=1.4)


def storey_structures(M):
    timber = []
    walls = []
    papers = []
    lattices = []
    stones = []
    # ---- mokoshi skirt storey
    mo_pos = _column_positions(MO_W, 2)
    timber += _lath_columns(mo_pos, MO_W, MO_Z - 0.34, MO_H + 0.34, MO_CR, M['lacquer_red'],
                            'col_mo')
    timber.append(_beam_frame(MO_W + 0.10, MO_Z + MO_H - 0.30, 0.44, 0.44, M['lacquer_red'],
                              'mo_beam'))
    wsp, psp = wall_bays(MO_W, MO_Z, MO_H, 2, sill=1.05, win_h=1.15, entrance=3, base_drop=0.80)
    walls.append(('mo', wsp))
    papers.append(('mo', psp))
    lattices.append(lattice_bars(M['lattice'], 'lat_mo', MO_W, MO_Z, MO_H, 2, 1.05, 1.15,
                                  entrance=3))
    # flashing where the skirt roof pierces storey 1's plaster. It has to sit on
    # the storey-1 wall plane and stop at the corners: a band pinned to the
    # skirt's own (wider) plane and sized 2*MO_W + margin throws four sheets out
    # past every corner, up through two storeys, which is exactly what it did.
    collar = []
    rf_mo = roof_for(5)
    try:
        zj = float(rf_mo.surface_z(W[0] - 0.06, 0.0))     # roof top at the wall face
    except Exception:
        zj = YBASE[0] + 1.25
    zc1 = min(zj + 0.10, YBASE[0] + H[0] - 1.35)
    zc0 = zc1 - 0.78
    for side in range(4):
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        ang = math.atan2(d[1], d[0])
        c = np.array([C[0], C[1]]) + d * (W[0] - 0.075)
        collar.append(((c[0], c[1], (zc0 + zc1) / 2), (2 * W[0] - 0.06, 0.24, zc1 - zc0),
                       (0, 0, ang)))
    walls.append(('mo_collar', collar))

    for i in range(5):
        y = YBASE[i]
        w = W[i]
        h = H[i]
        nint = 2 if i < 2 else 1
        pos = _column_positions(w, nint)
        drop = 0.0 if i == 0 else 0.42
        timber += _lath_columns(pos, w, y - drop, h + drop, CR[i], M['lacquer_red'],
                                'col%d' % i)
        timber.append(_beam_frame(w + 0.10, y + h - 0.32, 0.46, 0.46, M['lacquer_red'],
                                  'beam%d' % i))
        timber.append(_beam_frame(w + 0.26, y + h * 0.52, 0.24, 0.24, M['lacquer_red'],
                                  'nuki%d' % i))
        ent = 3 if i in (0, 1) else None
        sill = 1.05 if i == 0 else 0.92
        wsp, psp = wall_bays(w, y, h, nint, sill=sill, entrance=ent,
                             base_drop=(0.0 if i == 0 else 0.5))
        walls.append(('w%d' % i, wsp))
        papers.append(('p%d' % i, psp))
        wh = min(1.62, h - sill - 0.98)
        lattices.append(lattice_bars(M['lattice'], 'lat%d' % i, w, y, h, nint, sill, wh,
                                      entrance=ent))
        if i == 0:
            for (px, py, corner) in pos:
                b = geo.box('plinth', CR[i] * 3.1, CR[i] * 3.1, 0.34, mat=M['granite'],
                            coll=None, cz=0.17, uv_scale=1.0)
                geo.uv_upface(b, 0.7)
                geo.transform(b, loc=(C[0] + px, C[1] + py, -0.34))
                geo.xform_mesh(b)
                stones.append(b)
        # entrance steps up to the veranda on the south face of storey 1
    return timber, walls, papers, lattices, stones


def brackets(M):
    """Tokyo bracket sets.  Every block is hung from the soffit it carries, so the
    stepped arms land where the roof actually is instead of poking through it."""
    specs = []
    for i in range(5):
        rf = roof_for(i)
        w = W[i] + 0.14
        ncol = 5 if i < 2 else 4
        sc = 1.0 - 0.05 * i
        zb = YBASE[i] + H[i]
        for side in range(4):
            a = side * math.pi / 2
            d = np.array([math.cos(a), math.sin(a)])
            nrm = np.array([-d[1], d[0]])
            for k in range(ncol):
                t = -1 + 2.0 * k / (ncol - 1)
                q = np.array([C[0], C[1]]) + d * w + nrm * t * w
                _bracket(specs, q, a, rf, sc, zb)
        for k in range(4):
            a = np.pi / 4 + k * np.pi / 2
            q = np.array([C[0], C[1]]) + np.array([math.cos(a), math.sin(a)]) * (w * 1.38)
            _bracket(specs, q, a, rf, sc * 0.95, zb)
    rf = roof_for(5)
    for side in range(4):
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        for k in range(6):
            t = -1 + 2.0 * k / 5.0
            q = np.array([C[0], C[1]]) + d * (MO_W + 0.14) + nrm * t * MO_W
            _bracket(specs, q, a, rf, 0.98, MO_Z + MO_H)
    return geo.oriented_boxes('brackets', specs, mat=M['lacquer_red'], uv_scale=1.15)


def _bracket(specs, p_in, ang, rf, k=1.0, zbeam=0.0):
    p = np.array([p_in[0], p_in[1], 0.0], dtype=np.float64)
    o = np.array([math.cos(ang), math.sin(ang), 0.0])
    t = np.array([-o[1], o[0], 0.0])
    zax = np.array([0.0, 0.0, 1.0])
    r0 = math.hypot(p[0] - C[0], p[1] - C[1])
    th0 = math.atan2(p[1] - C[1], p[0] - C[0])

    def basis(rr, th):
        u = rf.u_of_r(rr, th)
        du = 0.03
        za = rf.z_of_u(min(1.0, u + du))
        zb = rf.z_of_u(max(-0.06, u - du))
        ra = rf.r_boundary(th, min(1.0, u + du))
        rb = rf.r_boundary(th, max(-0.06, u - du))
        al = -math.atan2(za - zb, max(1e-6, ra - rb))
        Y = -o * math.cos(al) + zax * math.sin(al)
        Z = zax * math.cos(al) + o * math.sin(al)
        return np.stack([t, Y, Z], 1)

    def soffit(rr, th):
        return rf.surface_z(rr, th) - rf.thick

    def block(xlat, yo, hang, dims, extra_tilt=0.0):
        rr = r0 + yo * k
        th = th0 + xlat / max(0.6, r0)
        ctr = p + o * (yo * k) + t * xlat
        ax = basis(rr, th)
        if extra_tilt:
            ax = ax @ _rot_z(0)          # lateral arms keep their basis
        zs = soffit(rr, th)
        h = dims[2] * k
        top = zs - hang * k
        c = np.array([ctr[0], ctr[1], top]) - ax[:, 2] * (h * 0.5)
        specs.append((tuple(c), (dims[0] * k, dims[1] * k, h), ax))

    def strut(xlat, yo, dims):
        """Compression block from the beam (or a lower arm) up to the soffit."""
        rr = r0 + yo * k
        th = th0 + xlat / max(0.6, r0)
        ctr = p + o * (yo * k) + t * xlat
        ax = basis(rr, th)
        zs = soffit(rr, th)
        zlo = zbeam + 0.06
        h = max(0.16, (zs - zlo))
        c = np.array([ctr[0], ctr[1], (zs + zlo) * 0.5])
        specs.append((tuple(c), (dims[0] * k, dims[1] * k, h * 0.98), ax))

    # cap block over the column head, then two outward-stepping arms
    strut(0.0, 0.10, (0.46, 0.52, 0.0))
    block(0.0, 0.62, 0.30, (0.24, 1.25, 0.17))
    block(0.0, 0.30, 0.44, (0.32, 0.32, 0.22))
    block(0.0, 1.02, 0.42, (0.32, 0.34, 0.24))
    block(0.0, 1.06, 0.60, (0.22, 1.80, 0.16))
    block(0.0, 1.80, 0.56, (0.32, 0.34, 0.26))
    block(0.0, 1.82, 0.74, (0.24, 0.26, 0.18))


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def square_railing(half, zbase, ztop, step=1.15, gap_south=None, corner_post=True):
    """Balustrade around a square platform or balcony, in plan-aligned bays."""
    main = []
    fine = []
    h = ztop - zbase
    for side in range(4):
        a = side * math.pi / 2
        d = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-d[1], d[0]])
        ang = math.atan2(d[1], d[0])
        if gap_south and side == 3:
            ts = [t for t in np.linspace(-1, 1, max(4, int(4 * half / step)) + 1)
                  if abs(t) * half > gap_south]
        else:
            n = max(3, int(round(2 * half / step)))
            ts = [-1.0 + 2.0 * k / n for k in range(n + 1)]
        pts = [np.array([C[0], C[1]]) + d * half + nrm * t * half for t in ts]
        for i, p in enumerate(pts):
            main.append(((p[0], p[1], (zbase + ztop) / 2),
                         (0.12 if (i in (0, len(pts) - 1) and corner_post) else 0.095,
                          0.12 if (i in (0, len(pts) - 1) and corner_post) else 0.095, h),
                         (0, 0, ang)))
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            L = float(np.linalg.norm(p1 - p0))
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            for zz in (ztop - 0.075, zbase + h * 0.38):
                main.append(((mx, my, zz), (L, 0.08, 0.10), (0, 0, ang)))
            nb = max(2, int(L / 0.165))
            for k in range(1, nb):
                t = k / nb
                fine.append(((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t,
                              (zbase + ztop) / 2 + 0.02), (0.032, 0.032, h * 0.76), (0, 0, ang)))
        # coping
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            L = float(np.linalg.norm(p1 - p0))
            main.append((((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, ztop + 0.045),
                         (L + 0.10, 0.15, 0.06), (0, 0, ang)))
    return main, fine


def railings(ring_r, zbase, ztop, step=1.18, gap_dir=None, gap_half=2.4):
    n = max(10, int(round(8 * ring_r / step)))
    main = []
    fine = []
    skip = []
    for i in range(n):
        a = i / n * TAU
        a2 = (i + 1) / n * TAU

        def in_gap(aa):
            if gap_dir is None:
                return False
            dd = abs((aa - gap_dir + np.pi) % TAU - np.pi)
            return dd < gap_half / max(1e-6, ring_r)
        x = C[0] + ring_r * math.cos(a)
        y = C[1] + ring_r * math.sin(a)
        if not in_gap(a):
            main.append(((x, y, (zbase + ztop) / 2), (0.11, 0.11, ztop - zbase), (0, 0, a)))
        if in_gap(a) or in_gap(a2):
            continue
        x2 = C[0] + ring_r * math.cos(a2)
        y2 = C[1] + ring_r * math.sin(a2)
        L = math.hypot(x2 - x, y2 - y)
        ang = math.atan2(y2 - y, x2 - x)
        for zz in (ztop - 0.075, zbase + (ztop - zbase) * 0.40):
            main.append((((x + x2) / 2, (y + y2) / 2, zz), (L, 0.08, 0.10), (0, 0, ang)))
        nb = max(2, int(L / 0.17))
        for k in range(1, nb):
            t = k / nb
            fine.append(((x + (x2 - x) * t, y + (y2 - y) * t, (zbase + ztop) / 2 + 0.02),
                         (0.032, 0.032, (ztop - zbase) * 0.78), (0, 0, ang)))
    return main, fine


# ------------------------------------------------------------------- finial
def finial(M):
    z = YRIDGE[4] + 0.05
    gold = M['gold']
    parts = [geo.revolve('fukubachi', [(0.0, z), (0.66, z + 0.03), (0.74, z + 0.24),
                                       (0.52, z + 0.48), (0.24, z + 0.60), (0.19, z + 0.70)],
                         segs=22, mat=gold, cap=True, cx=C[0], cy=C[1])]
    zc = z + 0.70
    nring = 9
    for i in range(nring):
        t = i / (nring - 1)
        parts.append(geo.torus('ring%d' % i, R=0.60 - 0.30 * t, r=0.082, segs=22, tub=8,
                               mat=gold, cz=zc + 0.10 + i * 0.40, cx=C[0], cy=C[1]))
    zt = zc + 0.10 + (nring - 1) * 0.40 + 0.34
    parts.append(geo.revolve('suien', [(0.0, zt), (0.36, zt + 0.05), (0.42, zt + 0.28),
                                       (0.22, zt + 0.36), (0.26, zt + 0.64), (0.0, zt + 0.72)],
                             segs=18, mat=gold, cap=False, cx=C[0], cy=C[1]))
    for i in range(12):
        a = i / 12 * TAU
        pet = geo.card('flame', w=0.19, h=0.44, mat=gold, cz=0.22, facing='y')
        geo.transform(pet, loc=(C[0] + 0.31 * math.cos(a), C[1] + 0.31 * math.sin(a), zt + 0.26),
                      rot=(0, -0.35, a + math.pi / 2))
        geo.xform_mesh(pet)
        parts.append(pet)
    parts.append(geo.revolve('roban', [(0.0, zt + 0.72), (0.44, zt + 0.76), (0.50, zt + 0.90),
                                       (0.28, zt + 0.99), (0.0, zt + 1.01)],
                             segs=20, mat=gold, cap=True, cx=C[0], cy=C[1]))
    zh = zt + 1.04
    # phoenix
    parts.append(geo.sphere('hoo_body', r=0.26, segs=12, rings=8, scale=(1.55, 0.72, 0.92),
                            mat=gold, cz=zh + 0.22, cx=C[0], cy=C[1]))
    head = geo.sphere('hoo_head', r=0.13, segs=10, rings=7, scale=(1.25, 0.9, 1.0), mat=gold,
                      cz=zh + 0.55, cx=C[0], cy=C[1])
    geo.transform(head, loc=(0.26, 0, 0))
    geo.xform_mesh(head)
    parts.append(head)
    beak = geo.cone('beak', 0.05, 0.22, segs=7, mat=gold)
    geo.transform(beak, loc=(C[0] + 0.46, C[1], zh + 0.55), rot=(0, math.pi / 2, 0))
    parts.append(beak)
    for sgn in (-1, 1):
        V = []
        F = []
        n = 5
        for i in range(n):
            t = i / (n - 1)
            ang = 0.30 + 0.80 * t
            rr = 0.12 + 0.66 * t
            V.append([C[0] + 0.02, C[1] + sgn * (0.13 + rr * 0.55 * math.cos(ang) * 1.6),
                      zh + 0.26 + rr * math.sin(ang) * 0.72])
            V.append([C[0] + 0.02, C[1] + sgn * (0.13 + rr * 0.55 * math.cos(ang) * 1.6),
                      zh + 0.26 + rr * math.sin(ang) * 0.72 - 0.055])
        for i in range(n - 1):
            F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
        w = geo.mk('wing', np.array(V), np.array(F, dtype=np.int32), mat=gold, smooth=True)
        geo.solidify(w, 0.03)
        parts.append(w)
    for i in range(4):
        a = -0.55 + i * 0.37
        pts = []
        for t in np.linspace(0, 1, 9):
            pts.append([C[0] - 0.16 - t * 0.80 * (1 + 0.16 * i),
                        C[1] + math.sin(a) * t * 0.62,
                        zh + 0.18 + t * 0.68 - 0.30 * t * t])
        parts.append(geo.tube('tail%d' % i, np.array(pts), 0.05, segs=6, mat=gold, uv_scale=1.5,
                              radius_at=lambda t: 0.055 * (1 - 0.75 * t)))
    return parts


def wind_chimes():
    specs = []
    for i in range(5):
        rf = roof_for(i)
        for k in range(4):
            a = np.pi / 4 + k * np.pi / 2
            p = rf.point(0.03, a)
            specs.append(((p[0], p[1], p[2] - 0.32), (0.05, 0.05, 0.56), (0, 0, a)))
            specs.append(((p[0], p[1], p[2] - 0.72), (0.19, 0.035, 0.30), (0, 0, a)))
    return geo.multi_box('pagoda_chimes', specs, mat=None, uv_scale=2.0)


# ------------------------------------------------------------------ assembly
def build(M, coll):
    objs = []
    timber, walls, papers, lattices, stones = storey_structures(M)
    br = brackets(M)
    timber += [br]
    timber += stones
    rp, rfine = square_railing(LY.PAD_R2 - 0.45, LY.TIER1_H - Z0 + 0.02,
                               LY.TIER1_H - Z0 + 1.06, step=1.2, gap_south=2.6)
    rp2, rfine2 = square_railing(MO_W + 0.02, MO_Z + MO_H + 0.62, MO_Z + MO_H + 1.52,
                                 step=1.15, gap_south=1.7)
    for i in (1, 2, 3, 4):
        bp, bf = square_railing(W[i] + 0.78, YBASE[i] + 0.02, YBASE[i] + 0.98,
                                step=0.95 - 0.06 * i, corner_post=True)
        rp += bp
        rfine += bf
    timber.append(geo.multi_box('pag_railing', rp + rp2, mat=M['lacquer_red'], uv_scale=1.2))
    timber.append(geo.multi_box('pag_balusters', rfine + rfine2, mat=M['lacquer_red'],
                                uv_scale=1.5))

    tiles = []
    shells = []
    discs = []
    ridges = []
    rafters = []
    for k, cfg in enumerate(ROOF_CFG):
        rf = Roof(*cfg, tip_up=TIPUP_CFG[k])
        tiles.append(rf.tile_courses(M['roof_tile'], 'tiles%d' % k))
        shells += rf.shell(M['lacquer_dark'], 'shell%d' % k)
        d = rf.eave_discs(M['roof_disc'], 'discs%d' % k, r=0.150 if k < 3 else 0.128)
        if d:
            discs.append(d)
        ridges += rf.hips(M['roof_tile'], 'hip%d' % k)
        ridges += rf.ridge(M['roof_tile'], 'ridge%d' % k)
        rafters.append(rf.rafters(M['lacquer_red'], 'raft%d' % k))
    timber += rafters

    ch = wind_chimes()
    geo.set_material(ch, M['bronze'])

    for name, group, ang in (('pagoda_timber', timber, 40),):
        j = geo.join([g for g in group if g is not None], name, coll=coll)
        if j is not None:
            geo.smooth_by_angle(j, ang)
            objs.append(j)

    wall_specs = []
    paper_specs = []
    for tag, sp in walls:
        wall_specs += sp
    for tag, sp in papers:
        paper_specs += sp
    wm = geo.multi_box('pagoda_walls', wall_specs, mat=M['stucco'], uv_scale=0.85)
    geo.link_only(wm, coll)
    geo.smooth_by_angle(wm, 42)
    objs.append(wm)

    pm = geo.multi_box('pagoda_shoji', paper_specs, mat=M['lattice'], uv_scale=0.42)
    geo.link_only(pm, coll)
    objs.append(pm)

    lj = geo.join(lattices, 'pagoda_lattice', coll=coll)
    if lj is not None:
        geo.smooth_by_angle(lj, 42)
        objs.append(lj)

    tj = geo.join(tiles + ridges, 'pagoda_roof_tiles', coll=coll)
    if tj is not None:
        geo.smooth_by_angle(tj, 44)
        objs.append(tj)

    sj = geo.join(shells, 'pagoda_roof_underside', coll=coll)
    if sj is not None:
        geo.smooth_all(sj)
        objs.append(sj)

    dj = geo.join(discs, 'pagoda_eave_tiles', coll=coll)
    if dj is not None:
        objs.append(dj)

    fj = geo.join(finial(M), 'pagoda_finial', coll=coll)
    if fj is not None:
        geo.smooth_by_angle(fj, 46)
        objs.append(fj)

    geo.link_only(ch, coll)
    objs.append(ch)
    for ob in objs:
        geo.transform(ob, loc=(0, 0, Z0))
        geo.xform_mesh(ob)
    return [o for o in objs if o is not None]
