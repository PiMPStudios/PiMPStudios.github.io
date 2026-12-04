"""
garden_arch.py -- traditional Japanese architecture for the pagoda garden.

Entry point: build(kit)

Constructs, in world space (Z up):
  * a detailed five-story pagoda on a two-tier stone plinth with grand stairs
  * a vermilion torii gate
  * a curved wooden footbridge across the koi pond
  * five kasuga stone lanterns
  * low bamboo/wood garden fences

All geometry is appended to the material batches of garden_kit; the caller
calls kit.finalize() afterwards to create one mesh per material.
"""

import math
import random
from mathutils import Vector

TAU = math.tau

WHITE = (1.0, 1.0, 1.0, 1.0)


def V(p):
    return Vector(p)


def lerp3(a, b, t):
    return (a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


# ---------------------------------------------------------------------------
# Roof construction
# ---------------------------------------------------------------------------

def edge_point(side, s, half):
    """Square eave edge point + outward normal.  s in [-1,1]."""
    if side == 0:      # south / front
        return (s * half, -half), (0.0, -1.0)
    if side == 1:      # east
        return (half, s * half), (1.0, 0.0)
    if side == 2:      # north / back
        return (-s * half, half), (0.0, 1.0)
    return (-half, -s * half), (-1.0, 0.0)


def roof_patch(kit, B, z_eave, half_out, half_in, rise, lift,
               seg_s=40, seg_t=11, seed=1, top_story=False):
    """One curved square roof ring with an up-swept eave silhouette."""
    rnd = random.Random(seed)
    roof = B["roof"]
    verts, uvs, faces = [], [], []
    under = len(verts)
    slope_len = math.hypot(half_out - half_in, rise)
    thickness = 0.24 if top_story else 0.21
    ncol = seg_s + 1
    nrow = seg_t + 1

    def zof(s, t):
        corner = abs(s)
        upt = lift * (0.32 * corner ** 3 + 0.68 * corner ** 7) * ((1.0 - t) ** 2.2)
        return z_eave + rise * (t ** 1.48) + upt

    # top surface (one patch per side, duplicates at corners -> crisp hip line)
    for side in range(4):
        base = len(verts)
        for j in range(nrow):
            t = j / seg_t
            for i in range(ncol):
                s = -1.0 + 2.0 * i / seg_s
                e, nrm = edge_point(side, s, half_out)
                inn, _ = edge_point(side, s, half_in)
                x = e[0] + (inn[0] - e[0]) * t
                y = e[1] + (inn[1] - e[1]) * t
                z = zof(s, t)
                verts.append((x, y, z))
                uvs.append((s * half_out * 0.30 + 0.5, t * slope_len * 0.30))
        for j in range(seg_t):
            for i in range(seg_s):
                a = base + j * ncol + i
                b = a + 1
                c = a + ncol + 1
                d = a + ncol
                faces.append((a, b, c, d))
    # underside (inverted, slightly thicker at the eave)
    for side in range(4):
        base = len(verts)
        for j in range(nrow):
            t = j / seg_t
            for i in range(ncol):
                s = -1.0 + 2.0 * i / seg_s
                e, _ = edge_point(side, s, half_out)
                inn, _ = edge_point(side, s, half_in)
                x = e[0] + (inn[0] - e[0]) * t
                y = e[1] + (inn[1] - e[1]) * t
                th = 0.15 + thickness * (1.0 - t)
                verts.append((x, y, zof(s, t) - th))
                uvs.append((s * half_out * 0.30 + 0.5, t * slope_len * 0.30))
        for j in range(seg_t):
            for i in range(seg_s):
                a = base + j * ncol + i
                b = a + 1
                c = a + ncol + 1
                d = a + ncol
                faces.append((d, c, b, a))
    # eave fascia strip (roof thickness at the outer edge)
    for side in range(4):
        base = len(verts)
        for j in (0, 1):
            for i in range(ncol):
                s = -1.0 + 2.0 * i / seg_s
                e, _ = edge_point(side, s, half_out)
                th = (0.15 + thickness) if j == 0 else 0.0
                verts.append((e[0], e[1], zof(s, 0.0) - th))
                uvs.append((s * half_out * 0.3, float(j)))
        for i in range(seg_s):
            a = base + i
            b = base + i + 1
            c = base + ncol + (i + 1)
            d = base + ncol + i
            if side in (1, 3):
                faces.append((b, a, d, c))
            else:
                faces.append((a, b, c, d))
    # inner eave fascia (rim ring)
    for side in range(4):
        base = len(verts)
        for j in (0, 1):
            for i in range(ncol):
                s = -1.0 + 2.0 * i / seg_s
                inn, _ = edge_point(side, s, half_in)
                z = zof(s, 1.0)
                verts.append((inn[0], inn[1], z - (0.0 if j == 0 else 0.15)))
                uvs.append((s * half_in * 0.3, float(j)))
        for i in range(seg_s):
            a = base + i
            b = base + i + 1
            c = base + ncol + (i + 1)
            d = base + ncol + i
            if side in (1, 3):
                faces.append((a, b, c, d))
            else:
                faces.append((b, a, d, c))
    roof.add(verts, faces, uvs=uvs, cols=[WHITE] * len(verts), smooth=True)

    # ---- eave-end round tile caps -------------------------------------
    cap_step = 0.42 if half_out > 5.5 else 0.38
    for side in range(4):
        ncap = max(8, int((2.0 * half_out) / cap_step))
        for i in range(ncap):
            s = -1.0 + 2.0 * (i + 0.5) / ncap
            e, nrm = edge_point(side, s, half_out)
            # lateral direction along the eave
            lat = V(((-nrm[1]), nrm[0], 0.0))
            z = zof(s, 0.0)
            r = 0.085 + 0.012 * math.sin(i * 2.1 + side)
            # tiny tiles read better if slightly proud and angled down
            p0 = V((e[0] + nrm[0] * 0.095, e[1] + nrm[1] * 0.095, z + 0.02))
            p1 = V((e[0] + nrm[0] * 0.36, e[1] + nrm[1] * 0.36, z - 0.055))
            kit.tube(roof, [p0, p1], [r, r * 0.92], sides=6, color=WHITE,
                     cap=True, smooth=True, uv_scale=0.5)
    # ---- hip ridges + ornaments ---------------------------------------
    hip_rnd = random.Random(seed + 5)
    for side in range(4):
        for sgn in (-1, 1):
            s = 1.0 * sgn
            e, _ = edge_point(side, s, half_out)
            inn, _ = edge_point(side, s, half_in)
            pts = []
            for j in range(7):
                t = j / 6.0
                x = e[0] + (inn[0] - e[0]) * t
                y = e[1] + (inn[1] - e[1]) * t
                pts.append((x, y, zof(s, t) + 0.045))
            prof = kit._profile_rect(0.115, 0.095, 0.017)
            kit.sweep(B["roof"], pts, prof, up_hint=(0, 0, 1), color=WHITE,
                      uv_scale=0.6, cap=True, smooth=False)
            # onigawara ornament at the eave tip
            ex, ey, ez = pts[0]
            kit.box(B["bronze"], (ex, ey, ez + 0.10), (0.20, 0.24, 0.24),
                    rot=(0, math.radians(18), math.atan2(-e[1], e[0]) * 0.02),
                    chamfer=0.025, color=WHITE)
            kit.sphere(B["gold"], (ex, ey, ez + 0.27), 0.085, subdiv=1,
                       color=(0.95, 0.77, 0.35, 1.0), smooth=True)
    return


def roof_top(kit, B, z_eave, half_out, half_in, rise, lift, seg_s=32, seg_t=8):
    roof_patch(kit, B, z_eave, half_out, half_in, rise + 0.18, lift + 0.15,
               seg_s=seg_s, seg_t=seg_t, top_story=False)


# ---------------------------------------------------------------------------
# Windows, doors, wall panels
# ---------------------------------------------------------------------------

def lattice_window(kit, B, pos, normal, width, height, z, style="paper",
                   bars_v=6, bars_h=3, protrude=0.055):
    """Shoji-style lattice window mounted on a wall face."""
    n = V((normal[0], normal[1], 0.0)).normalized()
    lat = V((-n.y, n.x, 0.0))
    c = V((pos[0] + n.x * protrude, pos[1] + n.y * protrude, z))
    p0 = c - lat * (width * 0.5) - V((0, 0, height * 0.5))
    p1 = c + lat * (width * 0.5) - V((0, 0, height * 0.5))
    p2 = c + lat * (width * 0.5) + V((0, 0, height * 0.5))
    p3 = c - lat * (width * 0.5) + V((0, 0, height * 0.5))
    if style == "paper":
        kit.quad(B["paper"], tuple(p0), tuple(p1), tuple(p2), tuple(p3),
                 color=(0.74, 0.65, 0.47, 1.0), smooth=False)
    else:
        kit.quad(B["black"], tuple(p0), tuple(p1), tuple(p2), tuple(p3),
                 color=(0.03, 0.03, 0.028, 1.0), smooth=False)
    # frame + slats use thin square beams (4-sided profile => cheap)
    fw = 0.075
    fd = 0.075
    # vertical frame
    for sx in (-1, 1):
        a = V((c.x + lat.x * sx * width * 0.5, c.y + lat.y * sx * width * 0.5,
               z - height * 0.5))
        b = a + V((0, 0, height))
        kit.beam(B["wood_dark"], tuple(a - n * 0.02), tuple(b - n * 0.02),
                 fw, fd, chamfer=0.008, uv_scale=0.6, cap=True)
    # horizontal frame
    for sz in (-1, 1):
        a = V((c.x, c.y, z + sz * height * 0.5)) - lat * (width * 0.5)
        b = V((c.x, c.y, z + sz * height * 0.5)) + lat * (width * 0.5)
        kit.beam(B["wood_dark"], tuple(a - n * 0.02), tuple(b - n * 0.02),
                 fw, fd, chamfer=0.008, uv_scale=0.6, cap=True)
    # inner vertical slats
    for i in range(bars_v):
        off = (-0.5 + (i + 0.5) / bars_v) * width
        a = c + lat * off - V((0, 0, height * 0.5 - 0.05)) + n * 0.035
        b = c + lat * off + V((0, 0, height * 0.5 - 0.05)) + n * 0.035
        kit.beam(B["wood_dark"], tuple(a), tuple(b), 0.032, 0.034,
                 chamfer=0.004, uv_scale=0.7, cap=True)
    for j in range(bars_h):
        off = (-0.5 + (j + 0.5) / bars_h) * height
        a = c - lat * (width * 0.5 - 0.045) + V((0, 0, off)) + n * 0.04
        b = c + lat * (width * 0.5 - 0.045) + V((0, 0, off)) + n * 0.04
        kit.beam(B["wood_dark"], tuple(a), tuple(b), 0.030, 0.034,
                 chamfer=0.004, uv_scale=0.7, cap=True)
    # sill
    a = c - lat * (width * 0.5 + 0.08) - V((0, 0, height * 0.5 + 0.045))
    b = c + lat * (width * 0.5 + 0.08) - V((0, 0, height * 0.5 + 0.045))
    kit.beam(B["wood_dark"], tuple(a - n * 0.02), tuple(b - n * 0.02),
             0.09, 0.12, chamfer=0.01, uv_scale=0.6, cap=True)


def double_door(kit, B, pos, normal, width, height, z, seed=0):
    """Vermilion/dark wooden double door with metal studs and ring handles."""
    n = V((normal[0], normal[1], 0.0)).normalized()
    lat = V((-n.y, n.x, 0.0))
    rnd = random.Random(seed)
    c = V((pos[0] + n.x * 0.05, pos[1] + n.y * 0.05, z))
    leaf = width * 0.5 - 0.02
    for side in (-1, 1):
        centre = c + lat * (side * (leaf * 0.5 + 0.02))
        # door leaf
        p0 = centre - lat * (leaf * 0.5) - V((0, 0, height * 0.5))
        p1 = centre + lat * (leaf * 0.5) - V((0, 0, height * 0.5))
        p2 = centre + lat * (leaf * 0.5) + V((0, 0, height * 0.5))
        p3 = centre - lat * (leaf * 0.5) + V((0, 0, height * 0.5))
        kit.quad(B["wood_dark"], tuple(p0 - n * 0.035), tuple(p1 - n * 0.035),
                 tuple(p2 - n * 0.035), tuple(p3 - n * 0.035),
                 color=WHITE)
        # vertical plank joints
        for k in (1, 2, 3):
            px = -leaf * 0.5 + leaf * k / 4.0
            a = centre + lat * px - V((0, 0, height * 0.5)) - n * 0.045
            b = centre + lat * px + V((0, 0, height * 0.5)) - n * 0.045
            kit.beam(B["wood_dark"], tuple(a), tuple(b), 0.025, 0.03,
                     chamfer=0.0, uv_scale=0.6, cap=True)
        # gold studs
        for gy in (-0.26, 0.0, 0.26):
            for gx in (-0.28, 0.28):
                q = centre + lat * (leaf * gx) + V((0, 0, height * gy)) - n * 0.06
                kit.sphere(B["gold"], tuple(q), 0.030, subdiv=1,
                           color=(1.0, 0.8, 0.36, 1.0), smooth=True)
        # ring handle (bronze)
        hq = centre + lat * (side * leaf * 0.17) + V((0, 0, -height * 0.05)) - n * 0.10
        kit.torus(B["bronze"], tuple(hq), 0.075, 0.014, segs=14, sides=5,
                  rot=(math.pi / 2, 0, 0), color=WHITE)
    # frame
    for sx in (-1, 1):
        a = c + lat * (sx * width * 0.5) - V((0, 0, height * 0.5 + 0.15))
        b = a + V((0, 0, height + 0.30))
        kit.beam(B["wood_ver"], tuple(a), tuple(b), 0.10, 0.15,
                 chamfer=0.012, uv_scale=0.6, cap=True)
    top = c + V((0, 0, height * 0.5 + 0.14))
    kit.beam(B["wood_ver"], tuple(top - lat * (width * 0.5 + 0.15)),
             tuple(top + lat * (width * 0.5 + 0.15)), 0.13, 0.18,
             chamfer=0.015, uv_scale=0.6, cap=True)
    # stone threshold
    kit.box(B["stone"], (c.x, c.y, z - height * 0.5 - 0.05),
            (width + 0.4, 0.45, 0.14), rot=(0, 0, math.atan2(n.y, n.x)),
            chamfer=0.02, uv_scale=0.4)


# ---------------------------------------------------------------------------
# Pagoda
# ---------------------------------------------------------------------------

def bracket_set(kit, B, centre, normals, z, seed=0):
    """Layered dougong bracket cluster at the top of a column."""
    base = B["wood_dark"]
    cx, cy = centre
    # base and cap blocks
    kit.box(base, (cx, cy, z - 0.04), (0.46, 0.46, 0.20),
            rot=(0, 0, 0.785), chamfer=0.025, uv_scale=0.55)
    kit.box(base, (cx, cy, z + 0.12), (0.62, 0.62, 0.16),
            rot=(0, 0, 0.0), chamfer=0.02, uv_scale=0.55)
    # fan of cantilever arms
    for nrm in normals:
        out = V((nrm[0], nrm[1], 0.0)).normalized()
        lat = V((-out.y, out.x, 0.0))
        for k in (-1, 0, 1):
            ang = k * math.radians(24)
            d = out * math.cos(ang) + lat * math.sin(ang)
            a = V((cx, cy, z + 0.20)) + d * 0.25
            b = V((cx, cy, z + 0.27)) + d * 0.95
            kit.beam(base, tuple(a), tuple(b), 0.10, 0.11,
                     chamfer=0.012, uv_scale=0.55, cap=True)
            # gold end cap
            kit.box(B["gold"], tuple(b + d * 0.005),
                    (0.12, 0.13, 0.10), rot=(0, 0, math.atan2(d.y, d.x)),
                    chamfer=0.012, color=WHITE)
        # two-tier arm supports
        kit.box(base, tuple(V((cx, cy, z + 0.27)) + out * 0.50),
                (0.16, 0.14, 0.16), rot=(0, 0, math.atan2(out.y, out.x)),
                chamfer=0.01, uv_scale=0.55)


def story(kit, B, idx, z_floor, next_floor, body, eave, next_body,
          balcony, is_bottom=False, is_top=False):
    rnd = random.Random(1000 + idx * 31)
    wall_h = 2.3
    wall_top = z_floor + wall_h
    eave_z = wall_top
    rise = (next_floor - eave_z - 0.25) if not is_top else 1.55
    if rise < 0.8:
        rise = 0.8
    inner = (next_body + balcony) if not is_top else 0.40
    lift = 0.52 if eave > 5.0 else 0.42

    # ---- roof ----------------------------------------------------------
    roof_patch(kit, B, eave_z, eave, inner, rise, lift,
               seg_s=40 if eave > 5 else 34, seg_t=11, seed=700 + idx,
               top_story=is_top)

    # ---- veranda deck --------------------------------------------------
    outer = body + balcony
    deck_z = z_floor
    dz = -0.15
    for side in range(4):
        if side == 0:
            kit.box(B["wood_warm"], (0, -body, deck_z + dz),
                    (2 * outer, balcony, 0.20), chamfer=0.02, uv_scale=0.55)
        elif side == 1:
            kit.box(B["wood_warm"], (body, 0, deck_z + dz),
                    (balcony, 2 * outer, 0.20), chamfer=0.02, uv_scale=0.55)
        elif side == 2:
            kit.box(B["wood_warm"], (0, body, deck_z + dz),
                    (2 * outer, balcony, 0.20), chamfer=0.02, uv_scale=0.55)
        else:
            kit.box(B["wood_warm"], (-body, 0, deck_z + dz),
                    (balcony, 2 * outer, 0.20), chamfer=0.02, uv_scale=0.55)
    # fascia band around deck
    for side in range(4):
        e, nrm = edge_point(side, 0, outer)
        if side == 0:
            kit.beam(B["wood_dark"], (-outer, -outer, deck_z - 0.24),
                     (outer, -outer, deck_z - 0.24), 0.09, 0.18,
                     chamfer=0.01, uv_scale=0.55)
        elif side == 1:
            kit.beam(B["wood_dark"], (outer, -outer, deck_z - 0.24),
                     (outer, outer, deck_z - 0.24), 0.09, 0.18,
                     chamfer=0.01, uv_scale=0.55)
        elif side == 2:
            kit.beam(B["wood_dark"], (outer, outer, deck_z - 0.24),
                     (-outer, outer, deck_z - 0.24), 0.09, 0.18,
                     chamfer=0.01, uv_scale=0.55)
        else:
            kit.beam(B["wood_dark"], (-outer, outer, deck_z - 0.24),
                     (-outer, -outer, deck_z - 0.24), 0.09, 0.18,
                     chamfer=0.01, uv_scale=0.55)

    # ---- railing -------------------------------------------------------
    rail_h = 0.95
    npost = max(4, int(2 * outer / 1.05))
    posts = []
    for side in range(4):
        e, nrm = edge_point(side, 0, outer)
        for i in range(npost + 1):
            s = -1.0 + 2.0 * i / npost
            p, nrm = edge_point(side, s, outer)
            posts.append((p[0], p[1], nrm))
    seen = set()
    for (x, y, nrm) in posts:
        key = (round(x, 2), round(y, 2))
        if key in seen:
            continue
        seen.add(key)
        kit.box(B["wood_ver"], (x, y, deck_z + rail_h * 0.5),
                (0.085, 0.085, rail_h), rot=(0, 0, math.atan2(nrm[1], nrm[0])),
                chamfer=0.008, uv_scale=0.6)
        kit.box(B["gold"], (x, y, deck_z + rail_h + 0.035),
                (0.065, 0.065, 0.06), chamfer=0.012, color=WHITE)
    # horizontal rails, two per side; the top rail is slightly thicker
    for side in range(4):
        p0, n0 = edge_point(side, -1, outer)
        p1, n1 = edge_point(side, 1, outer)
        for hh, th, ww in ((rail_h, 0.085, 0.085), (rail_h * 0.52, 0.065, 0.07)):
            kit.beam(B["wood_ver"],
                     (p0[0], p0[1], deck_z + hh),
                     (p1[0], p1[1], deck_z + hh), ww, th,
                     chamfer=0.008, uv_scale=0.6)
    # balusters (thin square sticks between the rails)
    for side in range(4):
        for i in range(npost * 2):
            s = -1.0 + 2.0 * (i + 0.25) / (npost * 2)
            p, _ = edge_point(side, s, outer)
            a = (p[0], p[1], deck_z + rail_h * 0.5)
            kit.beam(B["wood_ver"], a,
                     (p[0], p[1], deck_z + rail_h - 0.04), 0.028, 0.03,
                     chamfer=0.0, uv_scale=0.7, cap=True)

    # ---- plaster walls -------------------------------------------------
    wt = 0.18
    wall_h_eff = wall_h - 0.18
    for side in range(4):
        if side == 0:
            kit.box(B["plaster"], (0, -body + 0.10, z_floor + wall_h_eff * 0.5 + 0.02),
                    (2 * body - 0.02, wt, wall_h_eff), chamfer=0.012, uv_scale=0.30)
        elif side == 1:
            kit.box(B["plaster"], (body - 0.10, 0, z_floor + wall_h_eff * 0.5 + 0.02),
                    (wt, 2 * body - 0.02, wall_h_eff), chamfer=0.012, uv_scale=0.30)
        elif side == 2:
            kit.box(B["plaster"], (0, body - 0.10, z_floor + wall_h_eff * 0.5 + 0.02),
                    (2 * body - 0.02, wt, wall_h_eff), chamfer=0.012, uv_scale=0.30)
        else:
            kit.box(B["plaster"], (-body + 0.10, 0, z_floor + wall_h_eff * 0.5 + 0.02),
                    (wt, 2 * body - 0.02, wall_h_eff), chamfer=0.012, uv_scale=0.30)
    # sill and head beams + a mid band
    for side in range(4):
        p0, nrm = edge_point(side, -1, body + 0.06)
        p1, _ = edge_point(side, 1, body + 0.06)
        for zz, hh, ww in ((z_floor + 0.07, 0.16, 0.22),
                           (z_floor + wall_h * 0.62, 0.10, 0.10),
                           (z_floor + wall_h - 0.10, 0.22, 0.24)):
            kit.beam(B["wood_dark"], (p0[0], p0[1], zz),
                     (p1[0], p1[1], zz), ww, hh, chamfer=0.01, uv_scale=0.55)
    # corner posts and interior columns
    cols = []
    for side in range(4):
        for s in (-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0):
            p, nrm = edge_point(side, s, body)
            cols.append((p[0], p[1], nrm, side))
    col_map = {}
    for (x, y, nrm, side) in cols:
        key = (round(x, 2), round(y, 2))
        col_map.setdefault(key, {"x": x, "y": y, "n": []})["n"].append(nrm)
    for key, cd in col_map.items():
        x, y = cd["x"], cd["y"]
        nrm = cd["n"][0]
        # column with a slight taper
        pts = [(x, y, z_floor + 0.05), (x, y, z_floor + wall_h - 0.06)]
        kit.tube(B["wood_ver"], pts, [0.155, 0.125], sides=10, color=WHITE,
                 uv_scale=0.6, cap=True, smooth=True)
        # stone lotus base
        kit.disc(B["stone"], (x, y, z_floor + 0.10), 0.24, sides=10,
                 thickness=0.16, color=WHITE, smooth=True)
        kit.disc(B["stone"], (x, y, z_floor + 0.06), 0.27, sides=10,
                 thickness=0.06, color=WHITE, smooth=True)
        # bracket set at the top, fanning out along each exposed wall face
        normals = [(nn[0], nn[1], 0.0) for nn in cd["n"]]
        bracket_set(kit, B, (x, y), normals, z_floor + wall_h - 0.14,
                    seed=idx * 77 + int(x * 3 + y * 5))

    # ---- windows / doors ----------------------------------------------
    for side in range(4):
        face, nrm = edge_point(side, 0, body)
        n = V((nrm[0], nrm[1], 0.0))
        lat = V((-n.y, n.x, 0.0))
        for bay in (-2.0 / 3.0, 0.0, 2.0 / 3.0):
            centre = V((face[0] + lat.x * body * bay,
                        face[1] + lat.y * body * bay, 0.0))
            bay_w = 2 * body / 3.0
            if is_bottom and abs(bay) < 0.01:
                double_door(kit, B, (centre.x, centre.y),
                            (n.x, n.y), bay_w * 0.62, 1.95,
                            z_floor + 0.98, seed=idx + side)
                continue
            ww = bay_w * (0.60 if abs(bay) < 0.01 else 0.44)
            hh = 1.42 if idx > 0 else 1.45
            lattice_window(kit, B, (centre.x, centre.y), (n.x, n.y),
                           ww, hh, z_floor + 1.31,
                           style=("paper" if (abs(bay) < 0.01 or (idx + side + int(bay * 3)) % 3 != 0)
                                  else "black"),
                           bars_v=8 if ww > 1.0 else 5,
                           bars_h=4 if hh > 1.3 else 3, protrude=0.07)
            # dark wooden wainscot below the window
            kit.beam(B["wood_dark"], (centre.x - n.x * 0.01,
                                      centre.y - n.y * 0.01,
                                      z_floor + 0.20),
                     (centre.x - n.x * 0.01, centre.y - n.y * 0.01,
                      z_floor + 0.42), bay_w * 0.78, 0.09,
                     chamfer=0.008, uv_scale=0.6)
    # ---- rafters -------------------------------------------------------
    raf_n = max(9, int(2 * eave / 0.62))
    for side in range(4):
        for i in range(raf_n):
            s = -1.0 + 2.0 * (i + 0.5) / raf_n
            e, _ = edge_point(side, s, eave)
            inn, _ = edge_point(side, s, inner)
            pts = []
            for t in (0.94, 0.55, 0.10):
                x = e[0] + (inn[0] - e[0]) * t
                y = e[1] + (inn[1] - e[1]) * t
                th = 0.15 + 0.21 * (1.0 - t)
                zz = eave_z + rise * (t ** 1.48) - th - 0.025
                pts.append((x, y, zz))
            kit.tube(B["wood_dark"], pts, [0.035, 0.043, 0.05], sides=5,
                     color=WHITE, uv_scale=0.7, cap=True, smooth=True)
    # inner purlin just under the roof threshold
    for side in range(4):
        p0, _ = edge_point(side, -1, inner + 0.02)
        p1, _ = edge_point(side, 1, inner + 0.02)
        zz = eave_z + rise * (0.985 ** 1.48) - 0.28
        kit.beam(B["wood_dark"], (p0[0], p0[1], zz), (p1[0], p1[1], zz),
                 0.14, 0.18, chamfer=0.012, uv_scale=0.6)

    # ---- bracket support struts under the deck ------------------------
    nbr = max(5, int(2 * outer / 1.5))
    for side in range(4):
        for i in range(nbr):
            s = -1.0 + 2.0 * (i + 0.5) / nbr
            p, nrm = edge_point(side, s, outer - 0.12)
            a = V((p[0], p[1], deck_z - 0.18))
            b = V((p[0] - nrm[0] * 0.55, p[1] - nrm[1] * 0.55, deck_z - 0.52))
            kit.beam(B["wood_dark"], tuple(a), tuple(b), 0.07, 0.09,
                     chamfer=0.008, uv_scale=0.6, cap=True)


# ---------------------------------------------------------------------------
# Plinth, stairs, finial
# ---------------------------------------------------------------------------

def pagoda(kit, B):
    # two stone tiers, crisp and architectural
    kit.box(B["stone"], (0, 0, 0.38), (15.4, 15.4, 0.86),
            chamfer=0.025, uv_scale=0.32)
    kit.box(B["stone"], (0, 0, 1.33), (13.9, 13.9, 0.92),
            chamfer=0.025, uv_scale=0.32)
    # flush ashlar facing courses with fine joints
    tiers = ((7.70, (0.13, 0.47, 0.75), 0.30, 0.08),
             (6.95, (1.03, 1.38, 1.68), 0.30, 0.08))
    for half, rows, bh, depth in tiers:
        for ri, zc in enumerate(rows):
            for side in range(4):
                length = 2 * half
                n = max(5, int(length / 1.18))
                bw = (length / n) * 0.985
                for i in range(n):
                    shift = (0.5 / n) if (ri % 2) else 0.0
                    s = -1.0 + 2.0 * (((i + 0.5) / n + shift) % 1.0)
                    s = max(-1.0 + 0.5 / n, min(1.0 - 0.5 / n, s))
                    p, nrm = edge_point(side, s, half)
                    ang = math.atan2(nrm[1], nrm[0])
                    kit.box(B["stone"],
                            (p[0] + nrm[0] * (depth * 0.5 - 0.043),
                             p[1] + nrm[1] * (depth * 0.5 - 0.043), zc),
                            (depth, bw * 0.998, bh * 0.985),
                            rot=(0, 0, ang), chamfer=0.008, uv_scale=0.32)
        # coping stone
        for side in range(4):
            p0, _ = edge_point(side, -1, half + 0.045)
            p1, _ = edge_point(side, 1, half + 0.045)
            zz = 0.79 if half > 7.0 else 1.775
            kit.beam(B["stone"], (p0[0], p0[1], zz), (p1[0], p1[1], zz),
                     0.16, 0.16, chamfer=0.012, uv_scale=0.32)
    # corner quoin blocks slightly proud
    for side in range(4):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p, nrm = edge_point(side, sx, 7.70)
            if (sx, sy) != ((-1, -1), (1, -1), (1, 1), (-1, 1))[0] and False:
                pass
    # a few mossy stones hugging the foot of the plinth
    for k in range(8):
        a = TAU * k / 8 + 0.3
        r = 7.85 + 0.2 * math.sin(k * 2.3)
        px, py = math.cos(a) * r, math.sin(a) * r
        kit.rock(B["rock"], (px, py, 0.13), 0.22 + 0.10 * (k % 3),
                 seed=300 + k, subdiv=2, moss=0.9, sink=0.08)
    # top paving: shallow stone slabs with tight joints
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            kit.box(B["stone"], (ix * 1.965, iy * 1.965, 1.805),
                    (1.90, 1.90, 0.055), chamfer=0.012,
                    uv_scale=0.32)
    # grand south stair
    z0 = 0.0
    step_n = 9
    rise = 1.78 / step_n
    run = 0.31
    for i in range(step_n):
        z = z0 + rise * (i + 0.5)
        y = -6.95 - (step_n - i) * run
        kit.box(B["stone"], (0, y, z),
                (4.55, run * 1.03, rise * 1.04), chamfer=0.025,
                uv_scale=0.32)
        # tread nose
        kit.box(B["stone"], (0, y + run * 0.5, z + rise * 0.48),
                (4.62, 0.10, 0.09), chamfer=0.02, uv_scale=0.32)
    # stair side walls and balustrade posts
    for sx in (-1, 1):
        for i in range(step_n):
            z = z0 + rise * (i + 0.5)
            y = -6.95 - (step_n - i) * run
            kit.box(B["stone"], (sx * 2.45, y, z + 0.25),
                    (0.30, run * 1.03, 0.48 + i * rise * 0.35),
                    chamfer=0.02, uv_scale=0.32)
        for i in range(3):
            y = -7.0 - (step_n + 0.4) * run + i * (step_n * run / 2.4)
            kit.box(B["stone"], (sx * 2.45, y, 1.35),
                    (0.40, 0.40, 0.7), chamfer=0.04, uv_scale=0.32)
            kit.sphere(B["stone"], (sx * 2.45, y, 1.82), 0.19, subdiv=2,
                       scale=(1, 1, 0.9), color=WHITE, smooth=True)
    # small bronze bell under the first eave (south-east corner)
    kit.sphere(B["bronze"], (5.15, -5.3, 4.42), 0.22, subdiv=2,
               scale=(1, 1, 1.15), color=WHITE, smooth=True)
    kit.tube(B["bronze"], [(5.15, -5.3, 4.64), (5.15, -5.3, 5.12)], 0.035,
             sides=5, color=WHITE, cap=True, smooth=True)

    floors = [1.75, 5.20, 8.50, 11.65, 14.65]
    nexts = [5.20, 8.50, 11.65, 14.65, 18.2]
    bodies = [4.00, 3.60, 3.25, 2.90, 2.55]
    eaves = [6.90, 6.15, 5.40, 4.65, 3.90]
    balconies = [1.02, 0.98, 0.94, 0.90, 0.0]
    for i in range(5):
        story(kit, B, i, floors[i], nexts[i], bodies[i], eaves[i],
              bodies[i + 1] if i < 4 else 0.4,
              balconies[i], is_bottom=(i == 0), is_top=(i == 4))

    # ---- sorin finial --------------------------------------------------
    top = floors[4] + 2.3 + 1.55
    gold = B["gold"]
    kit.disc(B["bronze"], (0, 0, top + 0.06), 0.58, sides=16,
             thickness=0.18, smooth=True)
    kit.torus(B["bronze"], (0, 0, top + 0.22), 0.43, 0.055, segs=20, sides=6,
              rot=(0, 0, 0), color=WHITE)
    # lotus petals
    for i in range(12):
        a = TAU * i / 12
        p = (math.cos(a) * 0.32, math.sin(a) * 0.32, top + 0.30)
        kit.sphere(gold, p, 0.115, subdiv=1, scale=(0.8, 0.8, 1.7),
                   rot=(0, 0, a), color=(0.95, 0.76, 0.33, 1.0), smooth=True)
    kit.tube(gold, [(0, 0, top + 0.43), (0, 0, top + 2.15)], [0.105, 0.06],
             sides=8, color=(0.95, 0.76, 0.33, 1.0), cap=True, smooth=True)
    for i in range(9):
        z = top + 0.58 + i * 0.165
        r = 0.50 * (1.0 - i * 0.055)
        kit.torus(gold, (0, 0, z), r, 0.042, segs=20, sides=6,
                  rot=(0, 0, 0), color=(0.95, 0.76, 0.33, 1.0))
        if i in (1, 3, 5, 7):
            for k in range(4):
                a = TAU * k / 4 + math.pi / 4
                kit.sphere(gold, (math.cos(a) * (r + 0.08),
                                  math.sin(a) * (r + 0.08), z - 0.02),
                           0.06, subdiv=1, scale=(0.8, 0.8, 1.6),
                           color=(0.95, 0.76, 0.33, 1.0), smooth=True)
    # flame jewel
    kit.sphere(gold, (0, 0, top + 2.28), 0.16, subdiv=2, scale=(1, 1, 1.7),
               color=(1.0, 0.82, 0.38, 1.0), smooth=True)
    for k in range(4):
        a = TAU * k / 4
        kit.tube(gold, [(math.cos(a) * 0.08, math.sin(a) * 0.08, top + 2.32),
                        (math.cos(a) * 0.20, math.sin(a) * 0.20, top + 2.50)],
                 [0.035, 0.005], sides=4,
                 color=(0.95, 0.76, 0.33, 1.0), smooth=True)
    # four chains from roof corners
    for k in range(4):
        a = math.pi / 4 + TAU * k / 4
        start = (math.cos(a) * 3.9, math.sin(a) * 3.9, top - 1.55)
        end = (0, 0, top + 0.72)
        pts = []
        for j in range(9):
            t = j / 8.0
            sag = 0.45 * math.sin(math.pi * t)
            pts.append((start[0] * (1 - t), start[1] * (1 - t),
                        start[2] + (end[2] - start[2]) * t - sag))
        kit.tube(gold, pts, [0.026] * 9, sides=4,
                 color=(0.95, 0.76, 0.33, 1.0), cap=False, smooth=True)


# ---------------------------------------------------------------------------
# Torii gate
# ---------------------------------------------------------------------------

def torii(kit, B):
    tx, ty = kit.LAYOUT["torii"]
    gy = kit.ground_height(tx, ty)
    pillar_x = 2.35
    top = gy + 4.65
    ver = B["wood_ver"]
    for sx in (-1, 1):
        x = tx + sx * pillar_x
        g = kit.ground_height(x, ty)
        kit.tube(B["black"], [(x, ty, g - 0.10), (x, ty, g + 0.42)],
                 [0.34, 0.30], sides=12, color=WHITE, cap=True, smooth=True)
        kit.tube(ver, [(x, ty, g + 0.32), (x, ty, top)],
                 [0.245, 0.195], sides=12, color=WHITE, cap=True, smooth=True,
                 uv_scale=0.6)
        # base rings
        kit.torus(B["bronze"], (x, ty, g + 0.50), 0.27, 0.035, segs=16,
                  sides=5, color=WHITE)
        kit.torus(ver, (x, ty, g + 1.35), 0.26, 0.030, segs=16, sides=5,
                  color=WHITE)
    # nuki (lower tie)
    kit.beam(ver, (tx - 2.85, ty, gy + 3.15), (tx + 2.85, ty, gy + 3.15),
             0.24, 0.20, chamfer=0.02, uv_scale=0.6)
    # shimaki (second lintel)
    kit.beam(ver, (tx - 3.25, ty, gy + 4.02), (tx + 3.25, ty, gy + 4.02),
             0.30, 0.24, chamfer=0.03, uv_scale=0.6)
    # kasagi (top lintel, gently upswept at the ends)
    pts = []
    for i in range(21):
        s = -1.0 + 2.0 * i / 20
        x = tx + s * 3.55
        z = gy + 4.57 + 0.38 * (abs(s) ** 2.6)
        pts.append((x, ty, z))
    prof = kit._profile_rect(0.30, 0.38, 0.035)
    kit.sweep(ver, pts, prof, color=WHITE, uv_scale=0.6, cap=True, smooth=False)
    # black caps on kasagi ends
    for sx in (-1, 1):
        kit.box(B["black"], (tx + sx * 3.57, ty, gy + 4.98),
                (0.36, 0.43, 0.16), rot=(0, 0, 0), chamfer=0.02, color=WHITE)
    # central gakuzuka plaque: framed black board, gold edge, little roof
    pz = gy + 3.48
    kit.box(B["wood_dark"], (tx, ty, pz), (0.92, 0.12, 0.86),
            chamfer=0.022, uv_scale=0.6)
    kit.quad(B["black"], (tx - 0.34, ty - 0.095, pz - 0.32),
             (tx + 0.34, ty - 0.095, pz - 0.32),
             (tx + 0.34, ty - 0.095, pz + 0.32),
             (tx - 0.34, ty - 0.095, pz + 0.32),
             color=(0.028, 0.025, 0.022, 1.0))
    for sx, sz in ((-1, 1), (-1, -1), (1, 1), (1, -1)):
        kit.beam(B["gold"], (tx + sx * 0.375, ty - 0.115, pz + sz * 0.35),
                 (tx + sx * 0.245, ty - 0.115, pz + sz * 0.35),
                 0.038, 0.045, chamfer=0.006, color=WHITE)
    for sx in (-1, 1):
        kit.beam(B["gold"], (tx + sx * 0.36, ty - 0.115, pz - 0.29),
                 (tx + sx * 0.36, ty - 0.115, pz + 0.29),
                 0.038, 0.045, chamfer=0.006, color=WHITE)
    # plaque calligraphic line
    kit.quad(B["gold"], (tx - 0.12, ty - 0.12, pz - 0.03),
             (tx + 0.12, ty - 0.12, pz - 0.03),
             (tx + 0.12, ty - 0.12, pz + 0.03),
             (tx - 0.12, ty - 0.12, pz + 0.03),
             color=(0.55, 0.40, 0.14, 1.0))
    # miniature gable over the plaque
    kit.box(B["roof"], (tx, ty, pz + 0.53), (1.18, 0.62, 0.12),
            chamfer=0.025, uv_scale=0.5)
    kit.box(B["wood_dark"], (tx, ty, pz + 0.44), (1.28, 0.70, 0.08),
            chamfer=0.015, uv_scale=0.5)
    # vertical struts
    for sx in (-1, 1):
        kit.beam(ver, (tx + sx * 0.16, ty, gy + 3.28),
                 (tx + sx * 0.16, ty, gy + 4.40), 0.12, 0.12,
                 chamfer=0.01, uv_scale=0.6)
    # side wedges
    for sx in (-1, 1):
        kit.beam(B["wood_dark"], (tx + sx * 2.9, ty, gy + 3.20),
                 (tx + sx * 2.62, ty, gy + 4.06), 0.14, 0.12,
                 chamfer=0.01, uv_scale=0.6)


# ---------------------------------------------------------------------------
# Wooden footbridge
# ---------------------------------------------------------------------------

def bridge(kit, B):
    (ax, ay), (bx, by) = kit.LAYOUT["bridge"]
    d = Vector((bx - ax, by - ay, 0.0))
    span = d.length
    d.normalize()
    lat = Vector((-d.y, d.x, 0.0))
    # deck centerline high above the pond
    pts = []
    for i in range(25):
        t = i / 24.0
        x = ax + (bx - ax) * t
        y = ay + (by - ay) * t
        base = max(kit.ground_height(ax, ay), kit.ground_height(bx, by),
                   kit.WATER_Z) + 0.20
        z = base + 0.95 * math.sin(math.pi * t) ** 0.85
        pts.append((x, y, z))
    # two curved stringers
    for sx in (-1, 1):
        sp = [(p[0] + lat.x * sx * 0.92, p[1] + lat.y * sx * 0.92,
               p[2] - 0.17) for p in pts]
        kit.beam_pts(B["wood_warm"], sp, 0.22, 0.34, chamfer=0.025,
                     uv_scale=0.6)
    # planks: 0.26m deep, overlapping the arc continuously
    nplank = max(30, int(span / 0.27))
    for i in range(nplank):
        t = (i + 0.5) / nplank
        x = ax + (bx - ax) * t
        y = ay + (by - ay) * t
        tt = t * 24.0
        i0 = min(int(tt), 23)
        fr = tt - i0
        z = pts[i0][2] + (pts[i0 + 1][2] - pts[i0][2]) * fr
        kit.box(B["wood_warm"], (x, y, z - 0.06),
                (0.285, 1.98, 0.11),
                rot=(0, 0, math.atan2(d.y, d.x)),
                chamfer=0.014, uv_scale=0.55)
    # handrails: posts and rails
    for sx in (-1, 1):
        for i in range(0, 25, 2):
            t = i / 24.0
            x = ax + (bx - ax) * t
            y = ay + (by - ay) * t
            z = pts[i][2]
            px = x + lat.x * sx * 1.00
            py = y + lat.y * sx * 1.00
            kit.beam(B["wood_ver"], (px, py, z - 0.02),
                     (px, py, z + 0.82), 0.085, 0.09,
                     chamfer=0.010, uv_scale=0.6)
            kit.sphere(B["gold"], (px, py, z + 0.86), 0.065, subdiv=1,
                       scale=(1, 1, 0.8), color=WHITE, smooth=True)
        rail_pts = []
        for i in range(25):
            t = i / 24.0
            x = ax + (bx - ax) * t
            y = ay + (by - ay) * t
            z = pts[i][2]
            rail_pts.append((x + lat.x * sx * 1.00, y + lat.y * sx * 1.00,
                             z + 0.92))
        kit.beam_pts(B["wood_ver"], rail_pts, 0.09, 0.10,
                     chamfer=0.01, uv_scale=0.6)
        low = [(p[0], p[1], p[2] - 0.38) for p in rail_pts]
        kit.beam_pts(B["wood_ver"], low, 0.055, 0.065,
                     chamfer=0.008, uv_scale=0.6)
    # stone abutments
    for (x, y) in [(ax, ay), (bx, by)]:
        g = kit.ground_height(x, y)
        kit.box(B["stone"], (x, y, max(g, -0.4) - 0.10),
                (2.6, 3.0, 0.48), rot=(0, 0, math.atan2(d.y, d.x)),
                chamfer=0.05, uv_scale=0.32)
    # small wooden end caps
    for (x, y) in [(ax, ay), (bx, by)]:
        g = kit.ground_height(x, y)
        kit.box(B["wood_ver"], (x, y, g + 0.18), (0.5, 2.3, 0.28),
                rot=(0, 0, math.atan2(d.y, d.x)), chamfer=0.02, uv_scale=0.6)


# ---------------------------------------------------------------------------
# Stone lanterns
# ---------------------------------------------------------------------------

def hex_roof(kit, B, centre, radius, height, z):
    """Six-sided curved stone cap with lifted corners."""
    verts, faces, uvs = [], [], []
    rings, seg = 9, 6
    for j in range(rings):
        t = j / (rings - 1)
        for i in range(seg * 4):
            a = TAU * i / (seg * 4)
            rr = radius * (1.0 - 0.94 * t ** 0.85)
            # lift corners (every 90 deg is a face corner here)
            corner = abs(math.cos(a * 3))
            zz = z + height * (t ** 1.45) + 0.09 * (corner ** 4) * (1 - t) ** 2
            verts.append((centre[0] + math.cos(a) * rr,
                          centre[1] + math.sin(a) * rr, zz))
            uvs.append((i / (seg * 4), j / (rings - 1)))
    ncol = seg * 4
    for j in range(rings - 1):
        for i in range(ncol):
            a = j * ncol + i
            b = j * ncol + (i + 1) % ncol
            c = (j + 1) * ncol + (i + 1) % ncol
            d = (j + 1) * ncol + i
            faces.append((a, b, c, d))
    # cap
    top_i = len(verts)
    verts.append((centre[0], centre[1], z + height + 0.07))
    uvs.append((0.5, 1.0))
    for i in range(ncol):
        faces.append((top_i, (rings - 1) * ncol + i,
                      (rings - 1) * ncol + (i + 1) % ncol))
    B["stone"].add(verts, faces, uvs=uvs,
                   cols=[WHITE] * len(verts), smooth=True)


def stone_lantern(kit, B, x, y, seed=0):
    g = kit.ground_height(x, y)
    stone = B["stone"]
    rnd = random.Random(seed)
    # base
    kit.disc(stone, (x, y, g + 0.10), 0.46, sides=8, thickness=0.20,
             smooth=True)
    kit.disc(stone, (x, y, g + 0.23), 0.36, sides=8, thickness=0.12,
             smooth=True)
    # shaft
    kit.tube(stone, [(x, y, g + 0.28), (x, y, g + 1.05)],
             [0.17, 0.13], sides=8, color=WHITE, cap=True, smooth=True)
    for i in range(3):
        kit.torus(stone, (x, y, g + 0.37 + i * 0.23), 0.17, 0.018,
                  segs=12, sides=4, color=WHITE)
    # platform
    kit.disc(stone, (x, y, g + 1.10), 0.34, sides=8, thickness=0.12,
             smooth=True)
    # light box: six corner posts + glowing panels
    z0, hh, rr = g + 1.16, 0.55, 0.29
    for i in range(6):
        a = TAU * i / 6
        px, py = x + math.cos(a) * rr, y + math.sin(a) * rr
        kit.box(stone, (px, py, z0 + hh * 0.5), (0.055, 0.055, hh),
                rot=(0, 0, a), chamfer=0.008, uv_scale=0.4)
    for i in range(6):
        a0 = TAU * i / 6
        a1 = TAU * (i + 1) / 6
        cx = x + math.cos((a0 + a1) / 2) * (rr - 0.015)
        cy = y + math.sin((a0 + a1) / 2) * (rr - 0.015)
        lat = Vector((-math.sin((a0 + a1) / 2), math.cos((a0 + a1) / 2), 0))
        sa = (TAU / 6) * 0.5 * (rr - 0.03) * 0.94
        p0 = (cx - lat.x * sa, cy - lat.y * sa, z0 + 0.08)
        p1 = (cx + lat.x * sa, cy + lat.y * sa, z0 + 0.08)
        p2 = (cx + lat.x * sa, cy + lat.y * sa, z0 + hh - 0.08)
        p3 = (cx - lat.x * sa, cy - lat.y * sa, z0 + hh - 0.08)
        kit.quad(B["glow"], p0, p1, p2, p3,
                 color=(1.0, 0.72, 0.36, 1.0))
    # roof
    hex_roof(kit, B, (x, y), 0.52, 0.34, z0 + hh + 0.01)
    # jewel finial
    kit.sphere(stone, (x, y, z0 + hh + 0.42), 0.105, subdiv=2,
               scale=(1, 1, 1.25), color=WHITE, smooth=True)
    kit.disc(stone, (x, y, z0 + hh + 0.54), 0.11, sides=8, thickness=0.05,
             smooth=True)
    # mossy base stones
    for k in range(3):
        ax = x + rnd.uniform(-0.5, 0.5)
        ay = y + rnd.uniform(-0.5, 0.5)
        kit.rock(B["rock"], (ax, ay, kit.ground_height(ax, ay) + 0.07),
                 0.14 + rnd.random() * 0.12, seed=seed * 7 + k, subdiv=2,
                 moss=0.8, sink=0.05)


# ---------------------------------------------------------------------------
# Fences
# ---------------------------------------------------------------------------

def fence(kit, B, axis, coord, a0, a1, seed=0):
    """Terrain-following low garden fence with bamboo uprights."""
    rnd = random.Random(seed)
    if a0 > a1:
        a0, a1 = a1, a0
    length = a1 - a0
    npost = max(2, int(length / 2.5))
    posts = []
    for i in range(npost + 1):
        a = a0 + length * i / npost
        if axis == "W":
            x, y = coord, a
        elif axis == "E":
            x, y = coord, a
        else:
            x, y = a, coord
        # north fence gate opening
        if axis == "N" and -0.5 < x < 4.0:
            continue
        g = kit.ground_height(x, y)
        posts.append((x, y, g))
    # rails between posts
    for i in range(len(posts) - 1):
        x0, y0, g0 = posts[i]
        x1, y1, g1 = posts[i + 1]
        if abs(x1 - x0) + abs(y1 - y0) > 3.2:
            continue
        for zfrac, th in ((0.75, 0.075), (1.25, 0.06)):
            kit.beam(B["wood_warm"], (x0, y0, g0 + zfrac),
                     (x1, y1, g1 + zfrac), th, 0.055,
                     chamfer=0.006, uv_scale=0.6)
        # thin vertical bamboo slats between posts
        nslat = 8
        for k in range(1, nslat):
            t = k / nslat
            sx = x0 + (x1 - x0) * t
            sy = y0 + (y1 - y0) * t
            gs = kit.ground_height(sx, sy)
            slat_h = 1.32 + 0.08 * math.sin(k * 1.7 + i)
            kit.beam(B["wood_dark"], (sx, sy, gs + 0.05),
                     (sx, sy, gs + slat_h), 0.045, 0.045,
                     chamfer=0.0, uv_scale=0.7, cap=True)
    # posts with rounded caps and rope bindings
    for (x, y, g) in posts:
        kit.beam(B["wood_warm"], (x, y, g - 0.10), (x, y, g + 1.52),
                 0.12, 0.12, chamfer=0.015, uv_scale=0.6)
        kit.sphere(B["wood_warm"], (x, y, g + 1.55), 0.07, subdiv=1,
                   color=WHITE, smooth=True)
        for zz in (0.75, 1.25):
            kit.torus(B["black"], (x, y, g + zz), 0.085, 0.018,
                      segs=10, sides=4, color=(0.05, 0.04, 0.03, 1.0))
    # simple gate frame at the north opening
    if axis == "N":
        gate_x = 1.75
        gx0, gx1 = -0.6, 4.1
        for gx in (gx0, gx1):
            g = kit.ground_height(gx, coord)
            kit.beam(B["wood_warm"], (gx, coord, g - 0.1),
                     (gx, coord, g + 2.3), 0.18, 0.18,
                     chamfer=0.02, uv_scale=0.6)
        g = max(kit.ground_height(gx0, coord), kit.ground_height(gx1, coord))
        kit.beam(B["wood_warm"], (gx0 - 0.2, coord, g + 2.22),
                 (gx1 + 0.2, coord, g + 2.22), 0.22, 0.26,
                 chamfer=0.03, uv_scale=0.6)
        # little gate roof
        kit.box(B["roof"], (gate_x, coord, g + 2.48), (3.2, 0.9, 0.16),
                chamfer=0.03, uv_scale=0.5)
        kit.box(B["wood_dark"], (gate_x, coord, g + 2.35), (3.35, 0.95, 0.10),
                chamfer=0.02, uv_scale=0.5)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build(kit):
    B = {name: kit.batch(name) for name in (
        "wood_ver", "wood_warm", "wood_dark", "plaster", "stone", "roof",
        "gold", "bronze", "black", "glow", "paper", "rock")}
    before_v = sum(b.nv for b in B.values())
    before_t = sum(b.tris for b in B.values())
    pagoda(kit, B)
    torii(kit, B)
    bridge(kit, B)
    for i, (x, y, _z) in enumerate(kit.LAYOUT["lanterns"][:5]):
        stone_lantern(kit, B, x, y, seed=40 + i)
    for i, (axis, coord, a0, a1) in enumerate(kit.LAYOUT["fences"]):
        fence(kit, B, axis, coord, a0, a1, seed=90 + i)
    dv = sum(b.nv for b in B.values()) - before_v
    dt = sum(b.tris for b in B.values()) - before_t
    print(f"[arch] added {dv:,} verts / {dt:,} tris")
    return None
