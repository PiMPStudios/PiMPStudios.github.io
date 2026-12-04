"""Deterministic noise / math / spline helpers shared by every generator module.

All noise here is pure numpy so that generated heights, textures and scatter
decisions are reproducible and shared between the terrain mesh and the
object-placement code (objects are placed from the same analytic height field
that the terrain mesh is built from, so nothing ever floats or sinks).
"""
import numpy as np

TAU = np.pi * 2.0


# --------------------------------------------------------------------------
# hashing / value noise
# --------------------------------------------------------------------------
def _hash2(ix, iy, seed=0):
    """Integer lattice hash -> float64 in [0, 1)."""
    ix = ix.astype(np.int64)
    iy = iy.astype(np.int64)
    n = (ix * 374761393 + iy * 668265263 + int(seed) * 974634211) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = (n ^ (n >> 16)) & 0xFFFFFFFF
    return (n & 0xFFFFFF).astype(np.float64) / float(0x1000000)


def _smooth(t):
    return t * t * (3.0 - 2.0 * t)


def value_noise(x, y, seed=0):
    """Tileable-agnostic 2D value noise, output in [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = _smooth(x - x0)
    fy = _smooth(y - y0)
    a = _hash2(x0, y0, seed)
    b = _hash2(x0 + 1, y0, seed)
    c = _hash2(x0, y0 + 1, seed)
    d = _hash2(x0 + 1, y0 + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(x, y, octaves=4, lac=2.03, gain=0.5, seed=1, period=0):
    """Fractal Brownian motion value noise, output in [0, 1].

    period>0 makes the noise tile on that lattice size (used for seamless
    textures and for terrain that wraps into the far hills).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    amp = 1.0
    tot = 0.0
    norm = 0.0
    for o in range(octaves):
        if period:
            p = period * (2.0 ** o)
            nx = (np.asarray(x) % p)
            ny = (np.asarray(y) % p)
            # blend so the wrap seam is invisible-ish (cheap domain wrap)
            tot += amp * value_noise(nx, ny, seed + o)
        else:
            tot += amp * value_noise(x, y, seed + o)
        norm += amp
        amp *= gain
        x = x * lac
        y = y * lac
    return tot / norm


def ridged(x, y, octaves=4, lac=2.07, gain=0.5, seed=3):
    v = fbm(x, y, octaves=octaves, lac=lac, gain=gain, seed=seed)
    r = 1.0 - np.abs(v * 2.0 - 1.0)
    return r * r


def worley(x, y, seed=7, jitter=1.0):
    """Cellular / worley noise F1 distance. x,y are in cell units."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    best = np.full(x.shape, 1e9, dtype=np.float64)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx = ix + ox
            cy = iy + oy
            hx = _hash2(cx, cy, seed)
            hy = _hash2(cx, cy, seed + 101)
            px = ox + jitter * hx - fx
            py = oy + jitter * hy - fy
            d = px * px + py * py
            best = np.minimum(best, d)
    return np.sqrt(best)


def worley_f2(x, y, seed=11, jitter=1.0):
    """Second-closest cell distance - good for stone cracks / veins."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    d1 = np.full(x.shape, 1e9)
    d2 = np.full(x.shape, 1e9)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            px = ox + jitter * _hash2(cx, cy, seed) - fx
            py = oy + jitter * _hash2(cx, cy, seed + 101) - fy
            d = px * px + py * py
            n2 = np.minimum(d1, d2)
            d2 = np.maximum(d1, d2)
            d1 = np.minimum(d1, d)
            d2 = np.maximum(d2, np.minimum(d1, d))
            d1 = np.minimum(d1, d)
    return np.sqrt(d2) - np.sqrt(d1)


# --------------------------------------------------------------------------
# scalar shaping helpers
# --------------------------------------------------------------------------
def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a, b, t):
    return a + (b - a) * np.asarray(t, dtype=np.float64)


def clamp(x, lo=0.0, hi=1.0):
    return np.clip(x, lo, hi)


def gaussian(center, width, x):
    d = (np.asarray(x, dtype=np.float64) - center) / width
    return np.exp(-d * d)


# --------------------------------------------------------------------------
# curves
# --------------------------------------------------------------------------
def catmull_open(pts, samples_per_span=24, closed=False):
    """Sample a Catmull-Rom spline through pts (Nx2 or Nx3) -> (M,3 or 2)."""
    p = np.asarray(pts, dtype=np.float64)
    if p.shape[1] == 2:
        pass
    n = len(p)
    if closed:
        p = np.vstack([p, p[:1]])
        n = len(p)
    if n < 2:
        return p
    ext = np.vstack([p[0] + (p[0] - p[1]), p, p[-1] + (p[-1] - p[-2])])
    out = []
    spans = len(ext) - 3
    for i in range(spans):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        ts = np.linspace(0.0, 1.0, samples_per_span, endpoint=False)
        t2 = ts[:, None] ** 2
        t3 = t2 * ts[:, None]
        pt = 0.5 * ((2 * p1) + (-p0 + p2) * ts[:, None] +
                    (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                    (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        out.append(pt)
    out = np.vstack(out)
    if not closed:
        out = np.vstack([out, p[-1]])
    return out


def arc_resample(pts, step=1.0, closed=False):
    """Resample a polyline to constant spacing."""
    p = np.asarray(pts, dtype=np.float64)
    if closed:
        p = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total = seg.sum()
    n = max(2, int(total / step))
    s = np.linspace(0, total, n)
    cs = np.concatenate([[0], np.cumsum(seg)])
    out = np.empty_like(p[:1]).repeat(n, axis=0)
    for i, t in enumerate(s):
        k = int(np.clip(np.searchsorted(cs, t, side='right') - 1, 0, len(seg) - 1))
        f = (t - cs[k]) / max(1e-9, seg[k])
        out[i] = p[k] * (1 - f) + p[k + 1] * f
    return out


def radial_blob(center, base_radius, harmonics, n=180, jitter_seed=0):
    """Organic closed outline: radius modulated by smooth harmonics."""
    th = np.linspace(0, TAU, n, endpoint=False)
    r = float(base_radius)
    ang = np.zeros_like(th)
    rng = np.random.default_rng(jitter_seed)
    for k, (freq, amp, phase) in enumerate(harmonics):
        ang = ang + amp * np.sin(freq * th + phase)
    r = r * (1.0 + ang)
    x = center[0] + r * np.cos(th)
    y = center[1] + r * np.sin(th)
    return np.stack([x, y], axis=1), th, r


def polar_sdf(theta, base_radius, harmonics):
    """Radius of the blob outline at arbitrary angles (vectorised)."""
    r = float(base_radius)
    ang = np.zeros_like(theta)
    for freq, amp, phase in harmonics:
        ang = ang + amp * np.sin(freq * theta + phase)
    return r * (1.0 + ang)
