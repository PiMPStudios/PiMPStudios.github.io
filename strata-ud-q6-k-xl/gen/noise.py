"""Deterministic numpy noise toolkit used for procedural textures and terrain.

Everything here is pure numpy so results are reproducible across runs and
platforms (no dependence on Blender's internal noise for exported assets).
"""
import numpy as np

# ---------------------------------------------------------------------------
# hashing / value noise
# ---------------------------------------------------------------------------

_M32 = np.uint64(0xFFFFFFFF)


def _hash2(ix, iy, seed=0):
    """Integer 2D hash -> float in [0,1).  Wrapped 32-bit arithmetic."""
    x = (ix.astype(np.int64) & np.int64(0xFFFFFFFF)).astype(np.uint64)
    y = (iy.astype(np.int64) & np.int64(0xFFFFFFFF)).astype(np.uint64)
    n = (x * np.uint64(1597334677) + y * np.uint64(3812015801) +
         np.uint64(int(seed) * 2654435761 % 4294967296)) & _M32
    n = (n ^ (n >> np.uint64(15))) & _M32
    n = (n * np.uint64(2246822519)) & _M32
    n = (n ^ (n >> np.uint64(13))) & _M32
    n = (n * np.uint64(3266489917)) & _M32
    n = (n ^ (n >> np.uint64(16))) & _M32
    return (n & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


def _smooth(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value2(x, y, seed=0, period=None):
    """2D value noise, output ~[0,1].

    period: if given as (px, py) the noise tiles with that period in noise units.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = _smooth(x - x0)
    fy = _smooth(y - y0)
    if period is None:
        px = py = None
    else:
        px, py = int(period[0]), int(period[1])

    def h(ix, iy, s):
        if px is not None:
            ix = np.mod(ix, px)
        if py is not None:
            iy = np.mod(iy, py)
        return _hash2(ix, iy, s)

    a = h(x0, y0, seed)
    b = h(x0 + 1, y0, seed)
    c = h(x0, y0 + 1, seed + 1)
    d = h(x0 + 1, y0 + 1, seed + 2)
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(x, y, octaves=5, lac=2.03, gain=0.5, seed=0, lac0=1.0, period=None):
    """Fractal brownian motion. period=(p,p) keeps it tileable when lac is int-ish."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.zeros_like(x)
    amp = 1.0
    tot = 0.0
    f = lac0
    for i in range(octaves):
        pr = None if period is None else (max(1, int(round(period[0] * f))),
                                          max(1, int(round(period[1] * f))))
        out += amp * value2(x * f, y * f, seed + 17 * i, period=pr)
        tot += amp
        amp *= gain
        f *= lac
    return out / tot


def ridged(x, y, octaves=4, lac=2.1, gain=0.5, seed=0):
    v = fbm(x, y, octaves=octaves, lac=lac, gain=gain, seed=seed)
    r = 1.0 - np.abs(v * 2.0 - 1.0)
    return r * r


def warp(x, y, amount=1.0, octaves=3, seed=0, scale=1.0):
    """Domain warping - the secret sauce for organic stone/moss patterns."""
    wx = fbm(x * scale + 5.2, y * scale + 1.3, octaves=octaves, seed=seed + 41) - 0.5
    wy = fbm(x * scale + 9.1, y * scale - 3.7, octaves=octaves, seed=seed + 83) - 0.5
    return x + wx * amount, y + wy * amount


def worley(x, y, seed=0, jitter=1.0, period=None):
    """Cellular noise; returns (F1 distance, cell id float).

    period=(px,py) makes the feature-point lattice tile seamlessly.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    f1 = np.full(x.shape, 1e9)
    fid = np.zeros(x.shape)
    ppx = ppy = None
    if period is not None:
        ppx, ppy = int(period[0]), int(period[1])
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx, cy = xi + ox, yi + oy
            # hash on the wrapped lattice so the pattern tiles, but keep the
            # feature point at the unwrapped cell position
            hcx, hcy = (np.mod(cx, ppx), np.mod(cy, ppy)) if ppx is not None else (cx, cy)
            fx = _hash2(hcx, hcy, seed)
            fy = _hash2(hcx, hcy, seed + 7)
            qx = cx + 0.5 + (fx - 0.5) * 2.0 * jitter
            qy = cy + 0.5 + (fy - 0.5) * 2.0 * jitter
            d = (qx - x) ** 2 + (qy - y) ** 2
            m = d < f1
            f1 = np.where(m, d, f1)
            fid = np.where(m, _hash2(hcx, hcy, seed + 13), fid)
    return np.sqrt(f1), fid


def tiles(nx, ny):
    """Meshgrid helper with float dtype."""
    return np.meshgrid(np.linspace(0, nx[0], nx[1] if isinstance(nx, tuple) else nx,
                                   dtype=np.float64),
                       np.linspace(0, ny[0], ny[1] if isinstance(ny, tuple) else ny,
                                   dtype=np.float64))


def grid(w, h):
    """Return (X, Y) float arrays covering [0,w) x [0,h) at pixel resolution."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    return xx, yy


# ---------------------------------------------------------------------------
# colour helpers
# ---------------------------------------------------------------------------

def clamp01(a):
    return np.clip(a, 0.0, 1.0)


def ramp(v, stops):
    """Blender-style colour ramp.

    stops: list of (pos, (r,g,b)) or (pos, (r,g,b,a)) with 0<=pos<=1 sorted.
    Returns float array (...,3or4).
    """
    v = clamp01(np.asarray(v, dtype=np.float64))
    stops = sorted(stops, key=lambda s: s[0])
    nch = len(stops[0][1])
    out = np.zeros(v.shape + (nch,), dtype=np.float64)
    for i in range(v.size):
        vv = v.ravel()[i]
        c = None
        for j in range(len(stops) - 1):
            p0, c0 = stops[j]
            p1, c1 = stops[j + 1]
            if vv <= p1:
                t = 0.0 if p1 <= p0 else (vv - p0) / (p1 - p0)
                t = clamp01(t)
                c0 = np.array(c0, dtype=np.float64)
                c1 = np.array(c1, dtype=np.float64)
                c = c0 + (c1 - c0) * t
                break
        if c is None:
            c = np.array(stops[-1][1], dtype=np.float64)
        out.ravel()[i] = c
    return out


def ramp_fast(v, stops, nch=3):
    """Vectorised colour ramp (linear interpolation) - preferred for big arrays."""
    v = clamp01(np.asarray(v, dtype=np.float64))
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    idx = np.searchsorted(pos, v, side='right') - 1
    idx = np.clip(idx, 0, len(pos) - 2)
    p0 = pos[idx]
    p1 = pos[idx + 1]
    t = np.where(p1 > p0, (v - p0) / np.maximum(p1 - p0, 1e-9), 0.0)
    t = clamp01(t)[..., None]
    return cols[idx] * (1 - t) + cols[idx + 1] * t


def srgb(rgb):
    """linear -> srgb byte image."""
    a = np.clip(np.asarray(rgb, dtype=np.float64), 0, 1)
    out = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1.0 / 2.4) - 0.055)
    return (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def to_bytes(a):
    return (np.clip(np.asarray(a, dtype=np.float64), 0, 1) * 255.0 + 0.5).astype(np.uint8)


def luma(rgb):
    a = np.asarray(rgb, dtype=np.float64)
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def mix(a, b, t):
    t = np.asarray(t, dtype=np.float64)
    if t.ndim < np.asarray(a).ndim:
        t = t[..., None]
    return np.asarray(a, dtype=np.float64) * (1 - t) + np.asarray(b, dtype=np.float64) * t


def adjust(img, gamma=1.0, contrast=1.0, brightness=0.0, sat=1.0):
    a = np.asarray(img, dtype=np.float64) * brightness if brightness else np.asarray(img, dtype=np.float64)
    if brightness:
        a = np.asarray(img, dtype=np.float64) + brightness
    a = clamp01(a)
    if gamma != 1.0:
        a = np.power(a, 1.0 / gamma)
    if contrast != 1.0:
        a = clamp01((a - 0.5) * contrast + 0.5)
    if sat != 1.0:
        l = luma(a)[..., None]
        a = clamp01(l + (a - l) * sat)
    return a


def normal_from_height(h, strength=1.0, wrap=True):
    """Tangent-space normal map from a height field (h in [0,1])."""
    h = np.asarray(h, dtype=np.float64)
    if wrap:
        dx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
        dy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    else:
        dx = np.gradient(h, axis=1)
        dy = np.gradient(h, axis=0)
    dx *= -strength
    dy *= -strength
    n = np.stack([dx, dy, np.ones_like(dx) * 0.5], axis=-1)
    ln = np.sqrt((n ** 2).sum(-1, keepdims=True)) + 1e-9
    n = n / ln
    return to_bytes(n * 0.5 + 0.5)


def seamless_noise(w, h, cells=8, octaves=4, seed=0, gain=0.5):
    """Tileable fbm sampled over [0,1)^2 with `cells` base cells per axis."""
    xx, yy = grid(w, h)
    u = xx / float(w) * cells
    v = yy / float(h) * cells
    out = np.zeros((h, w))
    amp = 1.0
    tot = 0.0
    for i in range(octaves):
        p = int(cells) * (2 ** i)
        out += amp * value2(u * (2 ** i), v * (2 ** i), seed + 31 * i, period=(p, p))
        tot += amp
        amp *= gain
    return out / tot


def radial(w, h, cx=None, cy=None):
    cx = w / 2.0 if cx is None else cx
    cy = h / 2.0 if cy is None else cy
    xx, yy = grid(w, h)
    return np.sqrt(((xx - cx) / (w * 0.5)) ** 2 + ((yy - cy) / (h * 0.5)) ** 2)


def where_(cond, a, b):
    return np.where(cond, a, b)
