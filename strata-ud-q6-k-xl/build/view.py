#!/usr/bin/env blender
"""ASCII surface viewer - a text-mode 'render' for inspecting the scene while
iterating (silhouette, occlusion, layout, material distribution).

usage:
  blender --background garden.blend --python build/view.py -- \
      [--eye x,y,z] [--target x,y,z] [--fov 42] [--w 150] [--h 58] \
      [--mode shade|mat] [--samples 400000]
"""
import sys
import os
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import bpy
import numpy as np

MAT_LETTER = {
    "M_Ground": ",", "M_PathStone": "o", "M_ZenSand": ":", "M_Gravel": ".",
    "M_Rock": "O", "M_RockMoss": "&", "M_Slab": "8", "M_Moss": "%",
    "M_Wood": "w", "M_WoodDark": "b", "M_Lacquer": "R", "M_LacquerDark": "r",
    "M_BarkSakura": "|", "M_BarkPine": "}", "M_BarkMaple": "!",
    "M_Bamboo": "/", "M_RoofTile": "#", "M_RoofRidge": "A", "M_Plaster": "W",
    "M_Paper": "P", "M_Gold": "$", "M_Bronze": "B", "M_Iron": "i",
    "M_Mountain": "^", "M_Water": "~", "M_WetStone": "u", "M_Koi0": "k",
    "M_Koi1": "K", "M_Koi2": "J", "M_Koi3": "j", "M_Sakura": "*",
    "M_SakuraDeep": "x", "M_Maple": "M", "M_Pine": "Y", "M_BambooLeaf": "l",
    "M_Grass": ";", "M_Fern": "f", "M_Petal": "'", "M_Lily": "U",
    "M_Reed": "L", "M_LeafBall": "n", "M_LeafBallDark": "N", "M_Glow": "G",
    "M_Shadow": " ",
}


def parse_args():
    argv = sys.argv
    a = argv[argv.index("--") + 1:] if "--" in argv else []
    opts = dict(eye="46,-52,20", target="0,8,9", fov=42.0, w=150, h=56,
                mode="shade", samples=1500000, near="0.3")
    i = 0
    while i < len(a):
        if a[i].startswith("--") and i + 1 < len(a):
            key = a[i][2:]
            val = a[i + 1]
            opts[key] = int(val) if key in ("w", "h", "samples") else (
                float(val) if key == "fov" else val)
            i += 2
        else:
            i += 1
    return opts


def fan_tris(lv, ls, lt):
    counts = lt - 2
    tot = int(counts.sum())
    if tot <= 0:
        return None
    poly_of_tri = np.repeat(np.arange(len(lt), dtype=np.int64), counts)
    tri_start = np.repeat(ls, counts)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    k = np.arange(tot, dtype=np.int64) - first[poly_of_tri]
    A = lv[tri_start]
    B = lv[tri_start + k + 1]
    C = lv[tri_start + k + 2]
    return A, B, C, poly_of_tri


def gather(samples, skip=()):
    P, Nn, S = [], [], []
    rng = np.random.default_rng(11)
    objs = [o for o in bpy.context.scene.objects
            if o.type == 'MESH' and o.name not in skip]
    data = []
    total = 0.0
    for o in objs:
        me = o.data
        if not me.polygons:
            continue
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get('vertex_index', lv)
        ls = np.empty(len(me.polygons), dtype=np.int64)
        lt = np.empty(len(me.polygons), dtype=np.int64)
        me.polygons.foreach_get('loop_start', ls)
        me.polygons.foreach_get('loop_total', lt)
        tri = fan_tris(lv, ls, lt)
        if tri is None:
            continue
        A, B, C, poly_of_tri = tri
        nrm = np.cross(co[B] - co[A], co[C] - co[A])
        ar = 0.5 * np.linalg.norm(nrm, axis=1)
        total += ar.sum()
        data.append((o, co, A, B, C, poly_of_tri, nrm, ar))
    if total <= 0:
        return None
    for (o, co, A, B, C, poly_of_tri, nrm, ar) in data:
        frac = ar.sum() / total
        k = int(samples * frac)
        # perspective correction: compact objects near the target matter more
        # than their raw area suggests, so keep a healthy floor
        k = max(1200, k)
        pick = ar / ar.sum()
        idx = rng.choice(ar.size, size=k, p=pick)
        u = rng.random(k)
        v = rng.random(k)
        fl = (u + v) > 1.0
        u[fl] = 1.0 - u[fl]
        v[fl] = 1.0 - v[fl]
        w = 1.0 - u - v
        pts = co[A[idx]] * w[:, None] + co[B[idx]] * u[:, None] + co[C[idx]] * v[:, None]
        nrs = nrm[idx]
        ln = np.linalg.norm(nrs, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1.0
        nrs = nrs / ln
        mw = np.array(o.matrix_world)
        pts = pts @ mw[:3, :3].T + mw[:3, 3]
        nrs = nrs @ mw[:3, :3].T
        nn = np.linalg.norm(nrs, axis=1, keepdims=True)
        nn[nn < 1e-12] = 1.0
        nrs = nrs / nn
        if o.data.materials:
            mi = np.fromiter((p.material_index for p in o.data.polygons),
                             dtype=np.int64, count=len(o.data.polygons))
            names = [m.name if m else "?" for m in o.data.materials]
            letters = np.array([names[min(mi[p], len(names) - 1)]
                                for p in poly_of_tri[idx]])
        else:
            letters = np.array(["?"] * k)
        P.append(pts)
        Nn.append(nrs)
        S.append(letters)
    return np.vstack(P), np.vstack(Nn), np.concatenate(S)


def render(P, Nn, S, opts):
    W, H = int(opts['w']), int(opts['h'])
    eye = np.array([float(v) for v in str(opts['eye']).split(",")])
    tgt = np.array([float(v) for v in str(opts['target']).split(",")])
    fov = math.radians(float(opts['fov']))
    f = tgt - eye
    f = f / np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(f, up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, f)
    x = x / np.linalg.norm(x)
    y = np.cross(f, x)
    d = P - eye
    depth = d @ f
    uu = d @ x
    vv = d @ y
    keep = depth > float(opts['near'])
    P2, N2, S2, depth, uu, vv = P[keep], Nn[keep], S[keep], depth[keep], uu[keep], vv[keep]
    t = math.tan(fov * 0.5)
    aspect = (W / float(H)) * 0.52
    gx = (uu / (depth * t * aspect) * 0.5 + 0.5) * W
    gy = (1.0 - (vv / (depth * t) * 0.5 + 0.5)) * H
    ix, iy = gx.astype(np.int64), gy.astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ix, iy, depth, S2, N2 = ix[ok], iy[ok], depth[ok], S2[ok], N2[ok]
    cells = iy * W + ix
    order = np.argsort(-depth)
    grid_z = np.full(W * H, -1.0)
    grid_s = np.array([" "] * (W * H), dtype=object)
    grid_n = np.zeros((W * H, 3))
    ci = cells[order]
    grid_z[ci] = depth[order]
    grid_s[ci] = S2[order]
    grid_n[ci] = N2[order]
    return grid_z, grid_s, grid_n, W, H


def dilate(gz, gs, gn, W, H, iters=2):
    """Fill gaps between samples so surfaces read as solid."""
    for _ in range(iters):
        empty = gz < 0
        filled = ~empty
        for dj, di in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            sz = np.roll(np.roll(gz, dj, axis=0), di, axis=1) if gz.ndim == 2 else None
            break
        # work on 2-D views for clean shifting
        Z = gz.reshape(H, W)
        S = gs.reshape(H, W)
        N = gn.reshape(H, W, 3)
        E = (Z < 0)
        for (dj, di) in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            Zs = np.roll(np.roll(Z, dj, 0), di, 1)
            Ns = np.roll(np.roll(N, dj, 0), di, 1)
            take = E & (Zs >= 0)
            Z = np.where(take, Zs, Z)
            N = np.where(take[:, :, None], Ns, N)
            S = np.where(take, np.roll(np.roll(S, dj, 0), di, 1), S)
        gz, gs, gn = Z.reshape(-1), S.reshape(-1), N.reshape(-1, 3)
    return gz, gs, gn


def shade_chars(gz, gn, W, H, light, flat=False):
    ramp = " .:-=+*#%@"
    hits = gz >= 0
    lum = np.clip(gn @ light * 0.9 + 0.18, 0, 1)
    if hits.any():
        dmin, dmax = gz[hits].min(), gz[hits].max()
        fog = 1.0 - np.clip((gz - dmin) / max(dmax - dmin, 1e-6), 0, 1) * 0.45
        lum = np.clip(lum * fog, 0, 1)
    idx = np.clip((lum * (len(ramp) - 1)).astype(int), 0, len(ramp) - 1)
    chars = np.where(hits, np.array(list(ramp))[idx], ' ')
    return ["".join(chars[j * W:(j + 1) * W]) for j in range(H)]


def mat_chars(gz, gs, W, H):
    out = []
    for j in range(H):
        row = []
        for i in range(W):
            k = j * W + i
            row.append(' ' if gz[k] < 0 else MAT_LETTER.get(gs[k], '?'))
        out.append("".join(row))
    return out


def main():
    opts = parse_args()
    got = gather(int(opts['samples']))
    if got is None:
        print("no meshes")
        return
    P, Nn, S = got
    gz, gs, gn, W, H = render(P, Nn, S, opts)
    if str(opts.get('dilate', '1')) == '1':
        gz, gs, gn = dilate(gz, gs, gn, W, H, 3)
    light = np.array([0.45, -0.55, 0.70])
    light = light / np.linalg.norm(light)
    print("=== SHADED eye=%s target=%s fov=%s" % (opts['eye'], opts['target'], opts['fov']))
    for ln in shade_chars(gz, gn, W, H, light):
        print(ln)
    if opts['mode'] == 'mat':
        present = sorted(set(S.tolist()))
        print("=== MATERIALS legend: " +
              " ".join("%s=%s" % (MAT_LETTER.get(m, '?'), m[2:]) for m in present))
        for ln in mat_chars(gz, gs, W, H):
            print(ln)
    print("samples:", len(P))


main()
