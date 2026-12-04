"""Terrain, far hills, distant forest and the ground's vertex-colour paint."""
import numpy as np
import bpy

from . import geo, layout as LY
from .noise import fbm, smoothstep, worley, TAU


def _slopes(x, y, eps=2.5):
    gx = (LY.ground_h(x + eps, y) - LY.ground_h(x - eps, y)) / (2 * eps)
    gy = (LY.ground_h(x, y + eps) - LY.ground_h(x, y - eps)) / (2 * eps)
    return np.hypot(gx, gy)


def blur_grid(c, ny, nx, passes=2, keep=0.35):
    """Light blur of per-vertex colours over the regular heightfield lattice.

    Paint terms like slope are sampled at the grid pitch, so un-blurred they
    print a diamond checker across the whole garden.
    """
    g = c.reshape(ny, nx, 3)
    for _ in range(passes):
        up = np.roll(g, 1, 0); dn = np.roll(g, -1, 0)
        lf = np.roll(g, 1, 1); rt = np.roll(g, -1, 1)
        avg = (up + dn + lf + rt) * 0.25
        g = g * keep + avg * (1 - keep)
    return g.reshape(-1, 3)


def terrain_paint(V):
    """Per-vertex tint: sand at the waterline, moss in hollows, worn earth on
    slopes and under the canopy, gravel around the pagoda platform."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    sl = _slopes(x, y)
    ws = LY.water_sd(x, y)
    dpc = np.hypot(x - LY.PAGODA_C[0], y - LY.PAGODA_C[1])

    c = np.ones((len(V), 3))
    # broad moss / dry-grass patches
    p1 = fbm(x * 0.021 + 4.0, y * 0.021 - 2.0, octaves=4, seed=71)
    p2 = fbm(x * 0.058 - 9.0, y * 0.058 + 3.0, octaves=3, seed=83)
    c *= (0.90 + 0.19 * p1[..., None])
    c = c * (1 - 0.20 * smoothstep(0.55, 0.9, p2))[..., None] + \
        np.array([0.36, 0.47, 0.20])[None, :] * smoothstep(0.55, 0.9, p2)[..., None] * 0.36
    # moss in low, still corners
    hollow = smoothstep(0.10, 0.005, sl) * smoothstep(0.62, 0.86, p1)
    c = c * (1 - hollow[..., None]) + np.array([0.36, 0.62, 0.26]) * hollow[..., None]
    # sandy / muddy waterline
    shore = smoothstep(2.6, 0.15, ws) * smoothstep(-1.6, -0.25, ws)
    c = c * (1 - shore[..., None]) + np.array([0.86, 0.74, 0.50]) * shore[..., None]
    # underwater silt
    under = smoothstep(0.0, 1.2, -ws)
    c = c * (1 - under[..., None]) + np.array([0.13, 0.17, 0.14]) * under[..., None]
    # steep banks -> bare earth / stone
    steep = smoothstep(0.42, 0.95, sl)
    c = c * (1 - steep[..., None]) + np.array([0.62, 0.55, 0.44]) * steep[..., None]
    # gravel apron around the pagoda platform
    padg = smoothstep(LY.PAD_R1 + 6.5, LY.PAD_R1 + 0.6, dpc)
    c = c * (1 - padg[..., None] * 0.8) + np.array([0.78, 0.74, 0.62]) * (padg * 0.8)[..., None]
    # dry riverbed of the raked garden spills a little pale gravel outward
    lz = LY._zen_local(x, y)
    zenband = (smoothstep(LY.ZEN_W + 4.0, LY.ZEN_W + 0.5, np.abs(lz[0])) *
               smoothstep(LY.ZEN_L + 4.0, LY.ZEN_L + 0.5, np.abs(lz[1])))
    c = c * (1 - zenband[..., None] * 0.55) + np.array([0.90, 0.86, 0.72]) * (zenband * 0.55)[..., None]
    # path corridor wear
    wear = np.zeros(len(V))
    for key in ('main', 'west', 'east', 'east2', 'north'):
        P = LY.PATHS[key]
        dx = x[:, None] - P[None, :, 0]
        dy = y[:, None] - P[None, :, 1]
        d = np.sqrt((dx * dx + dy * dy).min(axis=1))
        wear = np.maximum(wear, smoothstep(2.5, 0.9, d))
    c = c * (1 - wear[..., None] * 0.45) + np.array([0.70, 0.63, 0.48]) * (wear * 0.45)[..., None]
    # distant ground greens up then blues into haze
    far = smoothstep(60.0, 170.0, dpc)
    c = c * (1 - far[..., None]) + np.array([0.44, 0.56, 0.48]) * far[..., None]
    return np.clip(c, 0.05, 1.0)


def far_paint(V):
    """Distant country: fields and hill grass, hazier and cooler with distance."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    d = np.hypot(x - LY.PAGODA_C[0], y - LY.PAGODA_C[1])
    p = fbm(x * 0.006, y * 0.006, octaves=3, seed=91)
    q = fbm(x * 0.017 - 5.0, y * 0.017 + 8.0, octaves=2, seed=173)
    c = np.ones((len(V), 3)) * (0.55 + 0.35 * p[..., None])
    c = c * np.array([0.62, 0.78, 0.46])[None, :]                  # woodland green
    c = c * (1 - 0.26 * q[..., None]) + np.array([0.72, 0.74, 0.44]) * (0.26 * q[..., None])
    haze = 0.52 * smoothstep(150.0, 640.0, d)
    c = c * (1 - haze[..., None]) + np.array([0.56, 0.64, 0.74]) * haze[..., None]
    c *= (0.80 + 0.34 * smoothstep(1.5, 11.0, z))[..., None]
    return np.clip(c, 0.05, 1.0)


def build(M, coll):
    out = []
    # ------------------------------------------------------- near garden floor
    terr = geo.grid_surface('terrain', LY.ground_h, (-86, -86, 86, 86), 248, 248,
                            mat=M['ground'], coll=coll, uv_scale=1.0 / 2.9)
    _ncols = len(terr.data.vertices) ** 0.5
    terr_cols = terrain_paint(_verts_np(terr))
    if abs(_ncols - round(_ncols)) < 1e-6:
        terr_cols = blur_grid(terr_cols, int(round(_ncols)), int(round(_ncols)), passes=2)
    geo.set_vcol(terr.data, terr_cols)
    geo.smooth_all(terr)
    out.append(terr)

    # ------------------------------------------------------------- far country
    # A single smooth "infinity valley" instead of a heightfield: a coarse fan
    # that starts exactly on the near grid's rim, fades to haze, and carries the
    # distant forest. Heightfields at this scale produced a washed band where
    # the coarse outer grid disagreed with the detailed inner one.
    far = distant_valley(M, coll)
    out.append(far)

    # stitch: lift the near grid rim so no seam shows against the far country
    _stitch_rim(terr, far)

    # ----------------------------------------------------------- distant wood
    out += distant_forest(M, coll)
    return out


def far_height(x, y):
    """The distant country: the garden's base field, then ridged hills rising
    beyond 150 m, with named peaks on the skyline. The distant forest is planted
    on this same surface, so nothing floats or sinks into a hillside."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = np.hypot(x - LY.PAGODA_C[0], y - LY.PAGODA_C[1])
    # inside the far belt the country continues the garden's own field, so the
    # coarse outer grid meets the detailed inner grid with no step or dip
    h = LY.ground_h(x, y)
    t = smoothstep(150.0, 430.0, d)
    rid = fbm(x * 0.0026 + 3.0, y * 0.0026 - 7.0, octaves=5, seed=131)
    h = h + t * (10.0 + 74.0 * rid ** 1.7)
    for (px, py, ph, pr) in ((-560.0, 700.0, 150.0, 400.0), (260.0, 860.0, 186.0, 460.0),
                             (820.0, 130.0, 128.0, 360.0), (-900.0, -300.0, 108.0, 420.0)):
        dd = np.hypot(x - px, y - py)
        h = h + ph * np.exp(-(dd / pr) ** 2)
    return np.maximum(h, -0.4)


def valley_h(x, y):
    """The country beyond the garden: the garden\'s own field fading into
    rolling ridged hills, then named peaks on the skyline. Analytic, so the
    valley fan, the distant forest and the near terrain all agree on heights."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = np.hypot(x - LY.PAGODA_C[0], y - LY.PAGODA_C[1])
    inner = LY.ground_h(x, y)
    ridge = smoothstep(210.0, 560.0, d) * (5.0 + 41.0 * fbm(x * 0.0027 + 3.0, y * 0.0027 - 7.0,
                                                            octaves=5, seed=131) ** 1.5)
    outer = LY.base_h(x, y) + ridge
    for (px, py, ph, pr) in ((-560.0, 700.0, 150.0, 400.0), (260.0, 860.0, 186.0, 460.0),
                             (820.0, 130.0, 128.0, 360.0), (-900.0, -300.0, 108.0, 420.0)):
        dd = np.hypot(x - px, y - py)
        outer = outer + ph * np.exp(-(dd / pr) ** 2)
    h = inner + (outer - inner) * smoothstep(120.0, 230.0, d)
    return np.maximum(h, -0.4)


def distant_valley(M, coll, r0=84.0, r1=940.0, nspoke=160, nrings=26):
    """Coarse smooth fan that stands in for the distant country.

    It starts on the near grid\'s rim so the two join without a step, then fades
    to haze. Deliberately low-poly: at that distance facets cost more than they
    say, and the whole thing is one draw call.
    """
    ang = np.linspace(0.0, TAU, nspoke + 1)
    tt = np.linspace(0.0, 1.0, nrings)
    rad = r0 + (r1 - r0) * tt ** 2.0
    A, R = np.meshgrid(ang, rad, indexing='ij')
    X = LY.PAGODA_C[0] + R * np.cos(A)
    Y = LY.PAGODA_C[1] + R * np.sin(A)
    Z = valley_h(X, Y)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    cols = nspoke + 1
    F = []
    for i in range(nrings - 1):
        a0 = i * cols
        for j in range(nspoke):
            F.append([a0 + j, a0 + j + 1, a0 + cols + j + 1, a0 + cols + j])
    F = np.array(F, dtype=np.int32)
    U = np.stack([(A.ravel() / TAU) * 6.0, (R.ravel() / 260.0)], axis=1)
    me = geo.mk('far_hills', V, F, mat=None, uv=U, coll=coll, smooth=True)
    d = np.hypot(V[:, 0] - LY.PAGODA_C[0], V[:, 1] - LY.PAGODA_C[1])
    p = fbm(V[:, 0] * 0.006, V[:, 1] * 0.006, octaves=3, seed=91)
    q = fbm(V[:, 0] * 0.017 - 5.0, V[:, 1] * 0.017 + 8.0, octaves=2, seed=173)
    c = (0.60 + 0.34 * p[..., None]) * np.array([0.55, 0.74, 0.40])[None, :]
    c = c * (1 - 0.22 * q[..., None]) + np.array([0.74, 0.76, 0.46]) * (0.22 * q[..., None])
    haze = 0.86 * smoothstep(115.0, 470.0, d)
    c = c * (1 - haze[..., None]) + np.array([0.72, 0.79, 0.88]) * haze[..., None]
    geo.set_vcol(me.data, np.clip(c, 0.05, 1.0))
    geo.set_material(me, M['ground_far'])
    geo.smooth_all(me)
    return me


def _cut_far_ring(ob, r_in):
    """Delete the faces of a big grid that fall inside the garden footprint."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    kill = [f for f in bm.faces
            if abs(f.calc_center_median().x) < r_in and abs(f.calc_center_median().y) < r_in]
    bmesh.ops.delete(bm, geom=kill, context='FACES_ONLY')
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _verts_np(ob):
    n = len(ob.data.vertices)
    co = np.empty(n * 3)
    ob.data.vertices.foreach_get('co', co)
    return co.reshape(n, 3)


def _stitch_rim(terr, far):
    V = _verts_np(terr)
    n = len(terr.data.vertices)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    edge = (np.abs(x) > 80.0) | (np.abs(y) > 80.0)
    if not edge.any():
        return
    fz = np.asarray(LY.ground_h(x[edge], y[edge]))
    # nudge near-grid rim towards the far surface (which is sampled coarser)
    co = V.copy()
    co[edge, 2] = 0.55 * co[edge, 2] + 0.45 * fz
    terr.data.vertices.foreach_set('co', np.ascontiguousarray(co).reshape(-1))
    terr.data.update()


def distant_forest(M, coll):
    """Merged conifer/broadleaf silhouettes ringing the valley for depth."""
    rng = np.random.default_rng(1501)
    parts = {'dark': [], 'mid': [], 'warm': []}
    for i in range(520):
        a = rng.uniform(0, TAU)
        r = rng.uniform(112.0, 340.0)
        x = LY.PAGODA_C[0] + r * np.cos(a)
        y = LY.PAGODA_C[1] + r * np.sin(a)
        z = float(valley_h(np.array([x]), np.array([y]))[0])
        if z < 0.2:
            continue
        h = rng.uniform(9.0, 24.0) * (0.8 + 0.85 * smoothstep(110.0, 330.0, r))
        w = h * rng.uniform(0.20, 0.34)
        conifer = rng.random() < 0.62
        if conifer:
            prof = [(0.0, 0.0), (w, h * 0.14), (w * 0.72, h * 0.45), (w * 0.42, h * 0.75),
                    (w * 0.14, h * 0.95), (0.0, h * 1.06)]
            segs = 7
        else:
            prof = [(0.0, 0.0), (w * 0.16, h * 0.30), (w * 0.9, h * 0.42), (w * 1.0, h * 0.66),
                    (w * 0.62, h * 0.9), (0.0, h * 1.02)]
            segs = 6
        t = geo.revolve('tree', prof, segs=segs, mat=None, coll=None, uv_scale=0.15, cap=False)
        geo.transform(t, loc=(x, y, z - 0.3), rot=(0, 0, rng.uniform(0, TAU)),
                      scale=(1, rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.2)))
        geo.xform_mesh(t)
        k = 'dark' if rng.random() < 0.45 else ('mid' if rng.random() < 0.7 else 'warm')
        parts[k].append(t)
    out = []
    tint = {'dark': (0.46, 0.58, 0.52), 'mid': (0.62, 0.72, 0.62), 'warm': (0.74, 0.68, 0.52)}
    for k, objs in parts.items():
        if not objs:
            continue
        m = geo.join(objs, 'far_forest_' + k, coll=coll)
        if m is None:
            continue
        geo.set_material(m, M['forest_far'])
        geo.set_vcol(m.data, np.tile(np.array(tint[k]), (len(m.data.vertices), 1)))
        geo.smooth_all(m)
        out.append(m)
    return out
