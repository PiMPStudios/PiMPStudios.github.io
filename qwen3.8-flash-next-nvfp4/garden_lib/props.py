"""Garden furniture: the objects that tell the visitor this is a Japanese garden.

  kasuga-doro   the stone lantern on every path - base, pedestal, fire box with
                window openings, six-sided roof with upturned corners, jewel
  okijitori     free-standing iron lantern on the pagoda platform
  torii         the gate, with curved kasagi, nuki and gakuzuka
  takenote-gaki bamboo fence running the garden edges
  tsukubai      stepping-stone water basin with a bamboo spout

Lantern flame objects are named so the web viewer can hang a point light on each
one after dark.
"""
import math
import numpy as np

from . import geo, layout as LY
from .noise import TAU, smoothstep


def _hex_prism(name, r, h, mat, cz=0.0, taper=1.0, segs=6):
    return geo.cylinder(name, r, r * taper, h, segs=segs, mat=mat, cz=cz)


def stone_lantern(rng, seed=0, scale=1.0):
    """Kasuga-style lantern, all stone, standing at the origin."""
    parts = []
    G = 'granite'
    S = 'mossy_stone'
    # ksoebuchi (foot plate) + tsukudai (pedestal) + ukebuchi (platform)
    foot = geo.cylinder('foot', 0.46, 0.40, 0.14, segs=8, cz=0.0)
    geo.bevel_edges(foot, 0.02, 1)
    parts.append((foot, S))
    pedestal = geo.revolve('pedestal', [(0.0, 0.14), (0.34, 0.14), (0.30, 0.30),
                                        (0.19, 0.52), (0.17, 0.86), (0.26, 0.98),
                                        (0.34, 1.06), (0.36, 1.12), (0.0, 1.12)],
                           segs=12)
    parts.append((pedestal, G))
    # hibukuro (fire box): six panels with a window gap in each, plus corner posts
    zb = 1.12
    box_h = 0.62
    r_in = 0.30
    for k in range(6):
        a = k / 6 * TAU + np.pi / 6
        px = 0.40 * math.cos(a)
        py = 0.40 * math.sin(a)
        panel_w = 0.36
        for (zc, hh) in ((zb + 0.10, 0.20), (zb + box_h - 0.09, 0.18)):
            b = geo.box('panel', panel_w, 0.075, hh, cx=px, cy=py, cz=zc, uv_scale=1.4)
            geo.transform(b, rot=(0, 0, a))
            geo.xform_mesh(b)
            parts.append((b, G))
    for k in range(6):
        a = k / 6 * TAU
        post = geo.box('post', 0.085, 0.085, box_h, cx=0.415 * math.cos(a),
                       cy=0.415 * math.sin(a), cz=zb + box_h / 2, uv_scale=1.3)
        geo.transform(post, rot=(0, 0, a))
        geo.xform_mesh(post)
        parts.append((post, G))
    # lattice paper screen inside the fire box (reads as a lit window)
    for k in range(6):
        a = k / 6 * TAU + np.pi / 6
        scr = geo.box('screen', 0.34, 0.03, box_h - 0.30, cx=0.30 * math.cos(a),
                      cy=0.30 * math.sin(a), cz=zb + box_h / 2, uv_scale=3.2)
        geo.transform(scr, rot=(0, 0, a))
        geo.xform_mesh(scr)
        parts.append((scr, 'lattice'))
    # flame / glow volume (viewer hangs a light on this at night)
    glow = geo.sphere('glow', r=0.15, segs=10, rings=7, scale=(1, 1, 1.25),
                      cz=zb + box_h * 0.45)
    parts.append((glow, 'lamp_glow'))
    # kasa (roof): hexagonal cap with a flared, upturned rim
    zr = zb + box_h
    rim = geo.cylinder('rim', 0.74, 0.60, 0.10, segs=6, cz=zr)
    parts.append((rim, S))
    cap = geo.revolve('cap', [(0.0, zr + 0.08), (0.66, zr + 0.08), (0.50, zr + 0.30),
                              (0.24, zr + 0.52), (0.13, zr + 0.62), (0.0, zr + 0.66)],
                     segs=6)
    parts.append((cap, S))
    for k in range(6):
        a = k / 6 * TAU + np.pi / 6
        tip = geo.box('kasa_tip', 0.19, 0.20, 0.13, cx=0.68 * math.cos(a),
                      cy=0.68 * math.sin(a), cz=zr + 0.13, uv_scale=1.2)
        geo.transform(tip, rot=(0, 0, a))
        geo.xform_mesh(tip)
        parts.append((tip, S))
    # hoju (jewel finial)
    jewel = geo.revolve('jewel', [(0.0, zr + 0.66), (0.11, zr + 0.68), (0.14, zr + 0.76),
                                  (0.09, zr + 0.88), (0.0, zr + 0.96)], segs=10)
    parts.append((jewel, G))
    for p, _ in parts:
        geo.transform(p, scale=(scale, scale, scale))
        geo.xform_mesh(p)
    return parts, 2.35 * scale


def iron_lantern(rng, seed=0, scale=1.0):
    """Okijitori: black iron lantern on three legs, near the pagoda."""
    parts = []
    R = 'iron'
    zb = 0.62
    for k in range(3):
        a = k / 3 * TAU
        leg = geo.box('leg', 0.075, 0.075, zb, cx=0.23 * math.cos(a),
                      cy=0.23 * math.sin(a), cz=zb / 2, uv_scale=1.6)
        geo.transform(leg, rot=(0, 0, a))
        geo.xform_mesh(leg)
        parts.append((leg, R))
    body = geo.revolve('body', [(0.0, zb), (0.36, zb), (0.40, zb + 0.07),
                                (0.30, zb + 0.14), (0.30, zb + 0.62), (0.42, zb + 0.70),
                                (0.44, zb + 0.76), (0.0, zb + 0.76)], segs=14)
    parts.append((body, R))
    for k in range(6):
        a = k / 6 * TAU + np.pi / 6
        scr = geo.box('screen', 0.26, 0.03, 0.40, cx=0.295 * math.cos(a),
                      cy=0.295 * math.sin(a), cz=zb + 0.38, uv_scale=3.6)
        geo.transform(scr, rot=(0, 0, a))
        geo.xform_mesh(scr)
        parts.append((scr, 'lattice'))
    glow = geo.sphere('glow', r=0.12, segs=10, rings=7, cz=zb + 0.36)
    parts.append((glow, 'lamp_glow'))
    roof = geo.revolve('roof', [(0.0, zb + 0.76), (0.56, zb + 0.78), (0.34, zb + 0.98),
                                (0.10, zb + 1.10), (0.0, zb + 1.16)], segs=6)
    parts.append((roof, R))
    for k in range(6):
        a = k / 6 * TAU + np.pi / 6
        tip = geo.box('tip', 0.15, 0.16, 0.10, cx=0.52 * math.cos(a), cy=0.52 * math.sin(a),
                      cz=zb + 0.82, uv_scale=1.2)
        geo.transform(tip, rot=(0, 0, a))
        geo.xform_mesh(tip)
        parts.append((tip, R))
    fin = geo.cone('finial', 0.07, 0.24, segs=8, cz=zb + 1.16)
    parts.append((fin, R))
    for p, _ in parts:
        geo.transform(p, scale=(scale, scale, scale))
        geo.xform_mesh(p)
    return parts, 1.9 * scale


def torii(rng, seed=0, width=6.4, scale=1.0):
    """Myojin-style torii: curved kasagi, nuki, gakuzuka, wrapped column bases."""
    parts = []
    hw = width * 0.5
    h = width * 0.72
    lean = width * 0.035
    for sx in (-1, 1):
        col = geo.cylinder('hashira', 0.255, 0.195, h, segs=14,
                           cz=0.0, cx=sx * (hw - lean), cy=0.0)
        geo.transform(col, rot=(0, -sx * 0.028, 0))
        geo.xform_mesh(col)
        parts.append((col, 'lacquer_red'))
        base = geo.cylinder('kamebara', 0.34, 0.30, 0.30, segs=14, cz=0.0,
                            cx=sx * (hw - lean), cy=0.0)
        parts.append((base, 'granite'))
        # ring bands
        for zz in (0.36, h * 0.72):
            band = geo.torus('band', R=0.225 + (h - zz) * 0.008, r=0.035, segs=16, tub=7,
                             cz=zz, cx=sx * (hw - lean - sx * h * 0.028), cy=0.0)
            parts.append((band, 'bronze'))
    # shimaki (second lintel) under kasagi (top lintel) - both gently curved
    z1 = h * 0.80
    nk = geo.box('nuki', width * 1.06, 0.30, 0.32, cz=z1, uv_scale=1.0)
    parts.append((nk, 'lacquer_red'))

    def lintel(name, halfspan, ztop, droop_amt, thick, depth, mat, nseg=9):
        specs = []
        for i in range(nseg):
            t = (i + 0.5) / nseg
            span = 2 * halfspan
            x = -halfspan + t * span

            def dz(tt):
                return -ztop + droop_amt * (abs(tt - 0.5) * 2.0) ** 2.2
            dt = 1.0 / nseg
            tang = np.array([x + span * dt - x, 0.0, dz(t + dt) - dz(t)], dtype=np.float64)
            tang /= max(1e-9, np.linalg.norm(tang))
            yv = np.array([0.0, 1.0, 0.0])
            zv = np.cross(yv, tang)
            zv /= max(1e-9, np.linalg.norm(zv))
            xv = np.cross(zv, yv) * -1.0
            seg_len = span / nseg * 1.06
            specs.append(((x, 0.0, dz(t) - thick * 0.5), (seg_len, depth, thick),
                          np.stack([xv, yv, zv], 1)))
        ob = geo.oriented_boxes(name, specs, uv_scale=1.0)
        geo.recalc_normals(ob)
        parts.append((ob, mat))

    ztop = h + 0.16
    lintel('kasagi', width * 0.74, ztop, 0.30, 0.26, 0.44, 'lacquer_dark')
    lintel('shimaki', width * 0.66, ztop - 0.26, 0.22, 0.14, 0.36, 'lacquer_dark')
    # gakuzuka (central strut) and name plate
    gz = geo.box('gakuzuka', 0.34, 0.26, max(0.2, ztop - 0.40 - z1 - 0.32),
                 cz=(z1 + 0.32 + ztop - 0.40) / 2, uv_scale=1.2)
    parts.append((gz, 'lacquer_red'))
    plate = geo.box('plate', 0.62, 0.06, 0.44, cz=(z1 + 0.32 + ztop - 0.40) / 2 + 0.02,
                    cy=-0.16, uv_scale=2.0)
    parts.append((plate, 'lacquer_dark'))
    for p, _ in parts:
        geo.transform(p, scale=(scale, scale, scale))
        geo.xform_mesh(p)
    return parts, h * scale


def stone_basin(rng, seed=0, scale=1.0):
    """Tsukubai: a rough basin on a stone plinth, with a bamboo spout."""
    parts = []
    plinth = geo.box('plinth', 0.62, 0.62, 0.44, cz=0.22, uv_scale=1.1)
    geo.bevel_edges(plinth, 0.03, 1)
    parts.append((plinth, 'granite'))
    bowl = geo.revolve('basin', [(0.0, 0.44), (0.34, 0.44), (0.40, 0.50), (0.42, 0.68),
                                 (0.36, 0.70), (0.33, 0.56), (0.0, 0.56)], segs=14)
    geo.noise_displace(bowl, amp=0.035, scale=2.2, seed=int(seed) + 3)
    parts.append((bowl, 'mossy_stone'))
    # bamboo spout (kakehi) leaning over the basin
    sp = geo.tube('spout', np.array([[-1.05, 0.30, 1.28], [-0.55, 0.22, 1.02],
                                     [-0.16, 0.10, 0.86]]), 0.055, segs=8)
    parts.append((sp, 'bamboo'))
    post = geo.cylinder('spout_post', 0.06, 0.06, 1.30, segs=8, cz=0.0, cx=-1.08, cy=0.32)
    parts.append((post, 'bamboo'))
    lip = geo.cylinder('spout_lip', 0.062, 0.062, 0.10, segs=8, cz=0.0, cx=-0.14, cy=0.09)
    geo.transform(lip, rot=(0, 0.5, 0))
    geo.xform_mesh(lip)
    parts.append((lip, 'bamboo'))
    for p, _ in parts:
        geo.transform(p, scale=(scale, scale, scale))
        geo.xform_mesh(p)
    return parts, 1.3 * scale


def fence_panel(rng, seed=0, height=1.05, len_panel=1.8):
    """Takenote-gaki: bamboo staves bound by two horizontal rails."""
    parts = []
    nstave = int(len_panel / 0.085)
    for i in range(nstave):
        x = -len_panel / 2 + (i + 0.5) * len_panel / nstave
        h = height * (0.94 + 0.06 * ((i % 3) / 2.0))
        st = geo.cylinder('stave', 0.032, 0.030, h, segs=6, cz=0.0, cx=x, cy=0.0)
        parts.append((st, 'bamboo'))
    for zz in (height * 0.72, height * 0.30):
        rail = geo.cylinder('rail', 0.038, 0.038, len_panel, segs=7, cz=0.0,
                            cx=0.0, cy=0.0)
        geo.transform(rail, rot=(0, math.pi / 2, 0))
        geo.xform_mesh(rail)
        geo.transform(rail, loc=(0, 0, zz))
        geo.xform_mesh(rail)
        parts.append((rail, 'bamboo'))
    for bx in (-len_panel / 2, len_panel / 2):
        post = geo.cylinder('post', 0.055, 0.05, height * 1.08, segs=8, cz=0.0, cx=bx, cy=0.0)
        parts.append((post, 'wood'))
    for p, _ in parts:
        pass
    return parts, height


# ------------------------------------------------------------------- placing
def _emit(M, coll, parts, name, mat_map, x, y, rot=0.0, sc=1.0, z=None, glow_names=()):
    """Join a prop's parts per material and drop it at (x, y, rot, sc)."""
    if z is None:
        z = LY.ground_h(x, y)
    groups = {}
    for ob, mname in parts:
        groups.setdefault(mname, []).append(ob)
    out = []
    for mname, lst in groups.items():
        j = geo.join(lst, '%s_%s' % (name, mname))
        if j is None:
            continue
        geo.set_material(j, M.get(mname, M['granite']))
        geo.transform(j, loc=(x, y, z), rot=(0, 0, rot), scale=(sc, sc, sc))
        geo.xform_mesh(j)
        geo.link_only(j, coll)
        j.name = name if mname != 'lamp_glow' else name + '_glow'
        out.append(j)
    return out


def build(M, coll):
    """All garden furniture."""
    rng = np.random.default_rng(31337)
    out = []
    stats = {}
    # ---- stone lanterns along the path
    for i, (x, y) in enumerate(LY.LANTERN_SPOTS):
        r2 = np.random.default_rng(500 + i * 7)
        parts, h = stone_lantern(r2, seed=i, scale=r2.uniform(0.86, 1.14))
        rot = rng.uniform(0, TAU)
        out += _emit(M, coll, parts, 'lantern_%02d' % i, M, x, y - 0.35, rot=rot,
                     sc=1.0)
        stats['lantern'] = stats.get('lantern', 0) + 1
    for i, (x, y) in enumerate(LY.LANTERN_ON_PAD):
        parts, h = stone_lantern(np.random.default_rng(640 + i), seed=i, scale=0.92)
        out += _emit(M, coll, parts, 'lantern_pad_%02d' % i, M, x, y,
                     rot=rng.uniform(0, TAU), z=LY.TIER2_H)
    # ---- iron lanterns flanking the pagoda steps
    for i, off in enumerate((-3.0, 3.0)):
        parts, h = iron_lantern(np.random.default_rng(700 + i), seed=i,
                                scale=np.random.default_rng(710 + i).uniform(0.9, 1.05))
        x = LY.PAGODA_C[0] + off
        y = LY.PAGODA_C[1] - LY.PAD_R2 - 1.9
        out += _emit(M, coll, parts, 'iron_lantern_%02d' % i, M, x, y,
                     rot=rng.uniform(0, TAU), z=LY.PAD_H - 0.1)
    # ---- the torii, on the approach axis facing the pagoda
    tx, ty = LY.PAGODA_C[0], LY.PAGODA_C[1] - 46.0
    out += _emit(M, coll, torii(rng, seed=1, width=6.6)[0], 'torii', M, tx, ty,
                 rot=0.0, sc=1.0)
    # ---- water basin beside the tea-side path
    bx, by = -13.4, -12.2
    out += _emit(M, coll, stone_basin(rng, seed=2, scale=1.05)[0], 'tsukubai', M,
                 bx, by, rot=np.deg2rad(118))
    # ---- bamboo fence along the garden edges
    nsec = 0
    for (a0, a1, rad) in LY.FENCE_ARCS:
        n = max(4, int((a1 - a0) * rad / 1.75))
        for i in range(n):
            a = a0 + (i + 0.5) / n * (a1 - a0)
            x = rad * math.cos(a)
            y = rad * math.sin(a)
            if LY.water_sd(x, y) < 0.8:
                continue
            parts, hh = fence_panel(rng, seed=i, height=rng.uniform(0.95, 1.2),
                                    len_panel=1.8)
            out += _emit(M, coll, parts, 'fence_%03d' % nsec, M, x, y,
                         rot=a + math.pi / 2, sc=1.0)
            nsec += 1
    stats['fence'] = nsec
    return stats
