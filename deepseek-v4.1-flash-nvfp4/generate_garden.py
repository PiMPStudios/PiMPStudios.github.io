# =============================================================================
#  KOMOREBI GARDEN  --  Procedural Japanese Pagoda Garden
#  Blender 5.3 · bpy · reproducible build script
#
#  Run:  blender -b --factory-startup --python generate_garden.py
#  Env:  RENDER=hero,pond,walk,aerial,detail   (default hero)
#        SAMPLES=140                          (Cycles samples)
# =============================================================================
import bpy
import bmesh
import math
import os
import sys
import json
import random
import time
import zlib
from math import pi, sin, cos, radians, sqrt, atan2, atan, hypot
from mathutils import Vector, Matrix, Euler, Quaternion, noise as mnoise
import numpy as np

# ----------------------------------------------------------------------------- config
ROOT = os.path.dirname(os.path.abspath(__file__))
TEXDIR = os.path.join(ROOT, "textures")
os.makedirs(TEXDIR, exist_ok=True)
STAGE = os.environ.get("STAGE", "full")
T0 = time.time()

R = random.Random(20240517)
NPRNG = np.random.default_rng(20240517)

def log(*a):
    print("[garden %6.1fs]" % (time.time() - T0), *a, flush=True)

# ----------------------------------------------------------------------------- colour helpers
def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)

def smoothstep(e0, e1, x):
    d = e1 - e0
    if abs(d) < 1e-9:
        d = 1e-9
    t = np.clip((x - e0) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def mix(a, b, t):
    if not isinstance(t, np.ndarray):
        t = np.asarray(t, np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return a * (1.0 - t) + b * t

def nrm(a):
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / max(1e-6, hi - lo)

# ----------------------------------------------------------------------------- tileable noise
def _smoother(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

def lat_noise(w, h, fx, fy, seed, aspect=1.0):
    """Tileable value noise, bilinear-smooth interpolation on a periodic lattice."""
    rng = np.random.default_rng(seed)
    g = rng.random((max(1, fy), max(1, fx))).astype(np.float32)
    if aspect != 1.0:
        g = np.repeat(g, 1, axis=0)
    xs = np.arange(w, dtype=np.float32) * (fx / w)
    ys = np.arange(h, dtype=np.float32) * (fy / h)
    x0 = np.floor(xs).astype(np.int32) % fx
    y0 = np.floor(ys).astype(np.int32) % fy
    x1 = (x0 + 1) % fx
    y1 = (y0 + 1) % fy
    tx = _smoother(xs - np.floor(xs))
    ty = _smoother(ys - np.floor(ys))
    g00 = g[y0][:, x0]; g10 = g[y0][:, x1]
    g01 = g[y1][:, x0]; g11 = g[y1][:, x1]
    top = g00 + (g10 - g00) * tx[None, :]
    bot = g01 + (g11 - g01) * tx[None, :]
    return top + (bot - top) * ty[:, None]

def fbm(w, h, fx=4.0, fy=None, octaves=4, seed=1, gain=0.5, lac=2.0):
    if fy is None:
        fy = fx * h / w
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for i in range(octaves):
        f = int(round(fx * lac ** i)); g = int(round(fy * lac ** i))
        out += amp * lat_noise(w, h, max(1, f), max(1, g), seed + i * 977)
        tot += amp; amp *= gain
    return out / tot

def ridged(w, h, fx=4.0, octaves=4, seed=3, gain=0.55):
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for i in range(octaves):
        f = int(round(fx * 2 ** i))
        n = lat_noise(w, h, f, f, seed + i * 331)
        out += amp * (1.0 - np.abs(n * 2.0 - 1.0))
        tot += amp; amp *= gain
    return out / tot

def warp_noise(w, h, fx, fy, wx, wy, seed, octaves=4, strength=1.0):
    """Domain-warped fbm for organic flow patterns."""
    base = fbm(w, h, fx, fy, octaves, seed)
    dx = fbm(w, h, 3, 3, 2, seed + 11) - 0.5
    dy = fbm(w, h, 3, 3, 2, seed + 23) - 0.5
    xs = np.clip(np.arange(w)[None, :] + dx * wx * strength, 0, w - 1).astype(np.int32)
    ys = np.clip(np.arange(h)[:, None] + dy * wy * strength, 0, h - 1).astype(np.int32)
    return base[ys, xs]

def normal_from_height(height, strength=2.2):
    h = height.astype(np.float32)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    nx = -dx * strength; ny = dy * strength
    nz = np.ones_like(h)
    l = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / l * 0.5 + 0.5, ny / l * 0.5 + 0.5, nz / l * 0.5 + 0.5], -1)

# ----------------------------------------------------------------------------- image save (through bpy, sRGB)
_SAVED = {}

def save_tex(name, rgb, alpha=None, normal=False, jpeg=False, quality=92, srgb=True):
    """rgb: HxWx3 float 0..1. Saves to textures/<name>.png|jpg. Returns path."""
    h, w = rgb.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(rgb, 0, 1)
    if alpha is not None:
        rgba[..., 3] = np.clip(alpha, 0, 1)
    rgba = np.flipud(rgba)  # blender images bottom-up
    img = bpy.data.images.get("T_" + name)
    if img is None:
        img = bpy.data.images.new("T_" + name, w, h, alpha=(alpha is not None))
    # NOTE: colorspace must be set before touching pixels (Blender regenerates the buffer otherwise)
    img.colorspace_settings.name = "Non-Color" if (normal or not srgb) else "sRGB"
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    if alpha is not None:
        img.alpha_mode = "STRAIGHT"
    ext = "jpg" if jpeg else "png"
    path = os.path.join(TEXDIR, f"{name}.{ext}")
    img.filepath_raw = path
    img.file_format = "JPEG" if jpeg else "PNG"
    if jpeg:
        try:
            img.save(quality=quality)
        except TypeError:
            img.save()
    else:
        img.save()
    _SAVED[name] = path
    log("texture", name, f"{w}x{h}", "alpha" if alpha is not None else "")
    return path

# =============================================================================
#  TEXTURE LIBRARY
# =============================================================================
def grain_field(w, h, seed, freq=9.0, warp_amt=2.0, vertical=True):
    """Wood grain grooves. vertical=True => fibres run along v (image height)."""
    s = 1.0 / max(w, h)
    xs = np.arange(w, dtype=np.float32)[None, :] / w
    ys = np.arange(h, dtype=np.float32)[:, None] / h
    warp = (fbm(w, h, 3, 6, 4, seed + 5) - 0.5) * warp_amt
    warp2 = (fbm(w, h, 6, 3, 3, seed + 9) - 0.5) * warp_amt * 0.4
    if vertical:
        u, v = xs, ys
        phase = u * freq + warp + warp2 * 0.3 + 0.08 * np.sin(v * 34.0)
    else:
        u, v = ys, xs
        phase = v * freq + warp + warp2 * 0.3 + 0.08 * np.sin(u * 26.0)
    bands = 0.5 + 0.5 * np.sin(phase * 2 * pi)
    bands = bands ** 1.8
    pores = fbm(w, h, 64, 128, 2, seed + 13)
    lines = ridged(w, h, 22, 3, seed + 17)
    hgt = bands * 0.65 + (1 - pores) * 0.25 + lines * 0.1
    return bands, pores, lines, hgt

def tex_wood(name, c_dark, c_light, seed, freq=9.0, worn=0.0, rough=0.42, jpeg=True):
    w = h = 512
    bands, pores, lines, hgt = grain_field(w, h, seed, freq)
    detail = fbm(w, h, 16, 40, 3, seed + 31)
    t = np.clip(0.32 + 0.52 * bands + (detail - 0.5) * 0.3, 0, 1)
    col = mix(c_dark, c_light, t)
    # dark resin lines
    line_mask = smoothstep(0.55, 0.92, 1.0 - bands) * smoothstep(0.35, 0.7, lines)
    col = mix(col, c_dark * 0.55, line_mask * 0.55)
    # micro pores
    pore_mask = smoothstep(0.62, 0.86, 1.0 - pores)
    col = mix(col, c_dark * 0.75, pore_mask * 0.22)
    # sun wear / patina patches
    patina = smoothstep(0.55, 0.85, fbm(w, h, 3, 5, 4, seed + 41))
    col = mix(col, c_light * 1.1 + 0.02, patina * worn)
    rough_map = np.clip(rough + (1 - bands) * 0.16 + (detail - 0.5) * 0.16 - worn * patina * 0.1, 0.05, 1.0)
    hmap = hgt * 0.9 + detail * 0.1
    save_tex(name + "_col", col, jpeg=jpeg)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(hmap, 2.6), normal=True, jpeg=False)
    return _SAVED[name + "_col"]

def tex_stone(name, base, dark=None, light=None, mossy=0.0, seed=100, size=512, rough=0.72):
    w = h = size
    n1 = fbm(w, h, 4, 4, 5, seed)
    n2 = fbm(w, h, 12, 12, 4, seed + 7)
    n3 = lat_noise(w, h, w // 2, h // 2, seed + 11)
    cracks = ridged(w, h, 5, 4, seed + 19)
    speck = lat_noise(w, h, w // 1, h // 1, seed + 23)
    light = light if light is not None else np.clip(base * 1.45 + 0.05, 0, 1)
    dark = dark if dark is not None else base * 0.5
    t = np.clip(0.42 + (n1 - 0.5) * 0.75 + (n2 - 0.5) * 0.45 + (speck - 0.5) * 0.18, 0, 1)
    col = mix(dark, light, t)
    # mineral flecks
    fleck = smoothstep(0.78, 0.96, lat_noise(w, h, size, size, seed + 29))
    col = mix(col, light * 1.2, fleck * 0.5)
    # fissures
    fiss = smoothstep(0.82, 0.99, cracks) * smoothstep(0.4, 0.7, n2)
    col = mix(col, dark * 0.55, fiss * 0.8)
    hmap = n2 * 0.5 + speck * 0.18 + n1 * 0.25 + fleck * 0.12 - fiss * 0.3
    if mossy > 0:
        m = smoothstep(0.52, 0.72, fbm(w, h, 4, 7, 4, seed + 37)) * mossy
        m *= smoothstep(0.3, 0.8, n2)
        moss_col = np.array([0.22, 0.28, 0.09], np.float32) * (0.7 + 0.6 * n3[..., None])
        col = mix(col, moss_col, m * 0.85)
        hmap += m * 0.25
    col = np.clip(col * 0.78, 0, 1)
    rough_map = np.clip(rough + (n2 - 0.5) * 0.2 + fiss * 0.1, 0.05, 1.0)
    save_tex(name + "_col", col, jpeg=True)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(hmap, 2.0), normal=True, jpeg=False)
    return _SAVED[name + "_col"]

def tex_roof(name):
    w = h = 512
    n = fbm(w, h, 5, 5, 4, 501)
    streaks = fbm(w, h, 3, 40, 3, 503)          # vertical subtle streaks
    speck = lat_noise(w, h, 256, 256, 507)
    lichen = smoothstep(0.62, 0.8, fbm(w, h, 7, 7, 4, 509)) * smoothstep(0.35, 0.7, distinct_blob(w, h, 511))
    base = np.array([0.115, 0.128, 0.133], np.float32)
    hi = np.array([0.28, 0.31, 0.32], np.float32)
    t = np.clip(0.3 + (n - 0.5) * 0.5 + (streaks - 0.5) * 0.6 + (speck - 0.5) * 0.2, 0, 1)
    col = mix(base, hi, t)
    col = mix(col, np.array([0.35, 0.37, 0.31], np.float32), lichen * 0.35)
    # glazed sheen streaks
    sheen = smoothstep(0.7, 1.0, streaks) * 0.12
    col += sheen[..., None]
    rough_map = np.clip(0.36 + (1 - t) * 0.3 + lichen * 0.3, 0.08, 1.0)
    hmap = n * 0.35 + streaks * 0.3 + speck * 0.1
    save_tex(name + "_col", col, jpeg=True)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(hmap, 1.4), normal=True, jpeg=False)

def distinct_blob(w, h, seed):
    n = fbm(w, h, 2, 2, 3, seed)
    return n ** 3

def tex_plaster(name):
    w = h = 512
    n = fbm(w, h, 4, 4, 4, 601)
    fine = lat_noise(w, h, 256, 256, 603)
    stains = smoothstep(0.55, 0.9, fbm(w, h, 2, 6, 4, 607))
    col = mix(np.array([0.78, 0.735, 0.64], np.float32), np.array([0.9, 0.865, 0.77], np.float32),
              np.clip(0.45 + (n - 0.5) * 0.7, 0, 1))
    col = mix(col, np.array([0.55, 0.51, 0.43], np.float32), stains * 0.25)
    col *= (0.97 + fine[..., None] * 0.05)
    rough_map = np.clip(0.66 + (fine - 0.5) * 0.2, 0.2, 1.0)
    save_tex(name + "_col", col, jpeg=True)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(n * 0.5 + fine * 0.5, 0.8), normal=True, jpeg=False)

def draw_ellipse(canvas, cx, cy, rx, ry, color, alpha=1.0, angle=0.0, soft=1.0, shade=None):
    h, w = canvas.a.shape
    pad = int(max(rx, ry) + 4)
    x0 = max(0, int(cx) - pad); x1 = min(w, int(cx) + pad + 1)
    y0 = max(0, int(cy) - pad); y1 = min(h, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx; dy = yy - cy
    ca, sa = cos(angle), sin(angle)
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    d = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    m = smoothstep(1.0, 1.0 - 0.06 * soft, d) * alpha
    c = np.asarray(color, np.float32)
    if shade is not None:
        t = np.clip(0.5 - v / (ry * 2.0), 0, 1)[..., None]
        c = c * (0.82 + 0.3 * t)
    canvas.composite(m, c, x0, y0, x1, y1)

class Canvas:
    def __init__(self, w, h, ss=2):
        self.ss = ss
        self.W, self.H = w, h
        self.w, self.h = w * ss, h * ss
        self.rgb = np.zeros((self.h, self.w, 3), np.float32)
        self.a = np.zeros((self.h, self.w), np.float32)

    def composite(self, mask, color, x0, y0, x1, y1):
        m = mask
        if m.shape != (y1 - y0, x1 - x0):
            m = m.reshape((y1 - y0, x1 - x0))
        dst_a = self.a[y0:y1, x0:x1]
        dst_c = self.rgb[y0:y1, x0:x1]
        sa = np.clip(m, 0, 1)
        out_a = sa + dst_a * (1 - sa)
        denom = np.maximum(1e-6, out_a)
        color = np.asarray(color, np.float32)
        for k in range(3):
            ck = color[k] if color.ndim == 1 else color[..., k]
            dst_c[..., k] = (ck * sa + dst_c[..., k] * dst_a * (1 - sa)) / denom
        dst_a[:] = out_a
        self.a[y0:y1, x0:x1] = dst_a
        self.rgb[y0:y1, x0:x1] = dst_c

    def finish(self, bg=None):
        if self.ss > 1:
            h, w = self.H, self.W
            rgb = self.rgb.reshape(h, self.ss, w, self.ss, 3).mean(axis=(1, 3))
            a = self.a.reshape(h, self.ss, w, self.ss).mean(axis=(1, 3))
        else:
            rgb, a = self.rgb, self.a
        if bg is not None:
            rgb = rgb * a[..., None] + np.asarray(bg, np.float32) * (1 - a[..., None])
            a = None
        return np.clip(rgb, 0, 1), a

def petal_mask_local(x, y, rx, ry, notch=0.26):
    """sakura petal pointing +x, base at (-0.4,0), rounded notched tip."""
    # profile width along the axis
    tx = (x + 0.45) / 1.45
    wprof = np.sin(np.clip(tx, 0, 1) * pi) ** 0.62 * ry
    inside = (np.abs(y) <= wprof) & (x > -0.45) & (x < 1.0)
    # round tip & notch
    tip = np.sqrt((x - 0.78) ** 2 + (y / (ry * 1.25)) ** 2) < 0.42
    inside = inside | tip
    hole = ((x - 1.02) ** 2 / (notch ** 2) + (y / (ry * 0.62)) ** 2) < 1.0
    inside = inside & ~hole
    # base rounded
    base = np.sqrt((x + 0.42) ** 2 + (y / ry) ** 2) < 0.22
    inside = inside | base
    return inside.astype(np.float32)

def draw_petal(canvas, cx, cy, L, angle, color, alpha=1.0, edge_color=None, shade=0.25):
    h, w = canvas.a.shape
    pad = int(L * 1.5) + 3
    x0 = max(0, int(cx) - pad); x1 = min(w, int(cx) + pad + 1)
    y0 = max(0, int(cy) - pad); y1 = min(h, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = (xx - cx) / L; dy = (yy - cy) / L
    ca, sa = cos(angle), sin(angle)
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    inside = petal_mask_local(u, v, 1.0, 0.42)
    # antialiased edge using a blurred mask
    m = inside
    for _ in range(2):
        m = (m + np.roll(m, 1, 0) + np.roll(m, -1, 0) + np.roll(m, 1, 1) + np.roll(m, -1, 1)) / 5.0
    m = np.clip(inside * 0.65 + m * 0.55, 0, 1) * alpha
    base_c = np.asarray(color, np.float32)
    g = np.clip(0.34 - u * shade, 0, 1)[..., None]
    c = base_c * (0.8 + 0.45 * g)
    if edge_color is not None:
        em = smoothstep(0.75, 1.0, 1.0 - np.abs(v) / 0.55).astype(np.float32)
        c = c * (1 - em[..., None]) + np.asarray(edge_color, np.float32) * em[..., None] * 0.6 + c * (1 - em[..., None]) * 0.0
        c = np.clip(c, 0, 1)
    canvas.composite(m, c, x0, y0, x1, y1)

def tex_cherry(name="cherry", seed=701, palette=None):
    W = H = 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(seed)
    S2 = 2
    # thin twig structure
    for i in range(5):
        x0, y0 = rng.uniform(0.25, 0.75) * W, rng.uniform(0.55, 0.95) * H
        x1, y1 = x0 + rng.uniform(-190, 190), y0 - rng.uniform(100, 230)
        for k in range(30):
            t = k / 30
            draw_ellipse(cv, (x0 + (x1 - x0) * t + sin(t * 6) * 9) * S2,
                         (y0 + (y1 - y0) * t) * S2, 1.6, 1.6,
                         np.array([0.24, 0.17, 0.14], np.float32), 0.85)
    # young leaves (small, dark green accents)
    for i in range(46):
        a = rng.uniform(0, 2 * pi); r = sqrt(rng.uniform(0, 1)) * 0.44 * W
        x = W / 2 + cos(a) * r; y = H / 2 + sin(a) * r
        c = (0.24, 0.31, 0.11) if i % 2 else (0.34, 0.40, 0.15)
        draw_tapered_leaf(cv, x, y, rng.uniform(0, 2 * pi), rng.uniform(10, 22), rng.uniform(3, 5),
                          c, (0.40, 0.45, 0.17), 0.85, ss=S2)
    pinks = palette or [(0.99, 0.89, 0.92), (0.98, 0.83, 0.88), (0.96, 0.76, 0.83),
                        (1.0, 0.93, 0.95), (0.92, 0.65, 0.75), (0.97, 0.80, 0.85),
                        (0.95, 0.71, 0.80)]
    if seed % 3 == 2:
        pinks = [(0.99, 0.90, 0.93), (0.97, 0.80, 0.86), (0.94, 0.70, 0.80),
                 (1.0, 0.94, 0.96), (0.90, 0.60, 0.72), (0.98, 0.84, 0.88)]
    if seed % 3 == 0:
        pinks = [(0.98, 0.86, 0.90), (0.95, 0.74, 0.82), (0.92, 0.62, 0.73),
                 (0.99, 0.90, 0.92), (0.97, 0.79, 0.84), (0.89, 0.56, 0.68)]
    flowers = []
    nflowers = 310
    for i in range(nflowers):
        a = rng.uniform(0, 2 * pi)
        r = sqrt(rng.uniform(0, 1)) * 0.455 * W
        edge = r / (0.455 * W)
        flowers.append((W / 2 + cos(a) * r, H / 2 + sin(a) * r * 0.95,
                        rng.uniform(7.0, 17.0) * (1.06 - edge * 0.22),
                        rng.uniform(0, 2 * pi), pinks[rng.integers(0, len(pinks))],
                        rng.uniform(0.75, 1.0)))
    for i in range(26):
        a = rng.uniform(0, 2 * pi); r = sqrt(rng.uniform(0.25, 1)) * 0.45 * W
        tx, ty = W / 2 + cos(a) * r, H / 2 + sin(a) * r
        r2 = rng.uniform(5, 10)
        draw_ellipse(cv, tx * S2, ty * S2, r2 * S2, r2 * 0.8 * S2,
                     np.array([0.83, 0.42, 0.55], np.float32), 0.9, angle=a)
    flowers.sort(key=lambda f: -f[2])
    for (x, y, sz, rot, col, al) in flowers:
        for k in range(5):
            ang = rot + k * 2 * pi / 5 + rng.uniform(-0.08, 0.08)
            px = x + cos(ang) * sz * 0.48
            py = y + sin(ang) * sz * 0.48
            draw_petal(cv, px * S2, py * S2, sz * S2, ang, col, al,
                       edge_color=(1.0, 0.95, 0.97), shade=0.10)
        draw_ellipse(cv, x * S2, y * S2, sz * 0.24 * S2, sz * 0.24 * S2,
                     np.array([0.90, 0.72, 0.46], np.float32), 1.0)
        draw_ellipse(cv, x * S2, y * S2, sz * 0.11 * S2, sz * 0.11 * S2,
                     np.array([0.55, 0.35, 0.14], np.float32), 1.0)
        for q in range(5):
            qa = q * 2 * pi / 5 + rot
            draw_ellipse(cv, (x + cos(qa) * sz * 0.18) * S2, (y + sin(qa) * sz * 0.18) * S2,
                         max(0.8, sz * 0.035) * S2, max(0.8, sz * 0.035) * S2,
                         np.array([1.0, 0.93, 0.70], np.float32), 0.9)
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def maple_outline(seed=0, n=140):
    rng = np.random.default_rng(900 + seed)
    pts = []
    for i in range(n):
        a = 2 * pi * i / n - pi / 2
        lobe = (0.5 + 0.5 * cos(5 * a)) ** 1.5
        r = 0.30 + 0.78 * lobe
        # serration
        r *= (1.0 + 0.035 * sin(a * 46))
        # deeper notch at the stem
        if abs(((a + pi) % (2 * pi)) - pi) < 0.32:
            r *= 0.7
        pts.append((cos(a) * r, sin(a) * r))
    # stem
    pts.extend([(0.02, -0.62), (0.05, -1.02), (-0.04, -1.02), (-0.07, -0.62)])
    return np.array(pts, np.float32)

def tex_maple(name="maple", seed=711):
    W = H = 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(seed)
    for i in range(3):
        x0 = rng.uniform(0.3, 0.7) * W; y0 = rng.uniform(0.6, 0.95) * H
        for s in range(28):
            t = s / 28
            draw_ellipse(cv, (x0 + sin(t * 4 + i) * 14) * 2, (y0 - t * 150) * 2, 2.4, 2.4,
                         np.array([0.22, 0.10, 0.08], np.float32), 0.85)
    leaves = []
    for i in range(58):
        a = rng.uniform(0, 2 * pi); r = sqrt(rng.uniform(0, 1)) * 0.37 * W
        leaves.append((W/2 + cos(a) * r, H/2 + sin(a) * r * 0.95, rng.uniform(20, 46),
                       rng.uniform(0, 2 * pi),
                       np.array([rng.uniform(0.45, 0.7), rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.09)], np.float32),
                       np.array([rng.uniform(0.7, 0.9), rng.uniform(0.12, 0.28), rng.uniform(0.04, 0.10)], np.float32)))
    leaves.sort(key=lambda l: l[2])
    leaves = [list(q) for q in leaves]
    if seed == 713:
        for q in leaves:
            q[3] += 0.4
            q[4] = np.array([0.30 + (q[4][0] - 0.45) * 0.5, 0.02, 0.03], np.float32)
    for (x, y, L, rot, c0, c1) in leaves:
        poly = maple_outline(seed=int(x) % 7)
        pad = int(L * 1.3) + 4
        x0 = max(0, int(x) - pad); x1 = min(W, int(x) + pad + 1)
        y0 = max(0, int(y) - pad); y1 = min(H, int(y) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u = (xx - x) / L; v = (yy - y) / L
        ca, sa = cos(rot), sin(rot)
        uu = u * ca + v * sa; vv = -u * sa + v * ca
        m = poly_mask(uu, vv, poly)
        # supersample AA by 2x2 offsets
        m2 = np.zeros_like(m)
        for ox in (-0.25, 0.25):
            for oy in (-0.25, 0.25):
                m2 += poly_mask(uu + ox * 2.0 / L, vv + oy * 2.0 / L, poly)
        m = np.clip(m * 0.4 + m2 * 0.15, 0, 1)
        t = np.clip(vv * 0.45 + 0.55, 0, 1)[..., None]
        c = c0 * (0.82 + 0.4 * (1 - t)) + c1 * t * 0.5
        ang = np.arctan2(vv, uu)
        veins = np.abs(np.sin(ang * 2.5 + 0.25)) ** 0.5
        c *= (1.0 - veins[..., None] * 0.16)
        c *= (1.0 + (rng.random() - 0.5) * 0.12)
        sa_a = np.clip(m, 0, 1) * 0.99
        dst_a = cv.a[y0:y1, x0:x1]
        out_a = sa_a + dst_a * (1 - sa_a)
        denom = np.maximum(1e-6, out_a)
        for k in range(3):
            cv.rgb[y0:y1, x0:x1, k] = (c[..., k] * sa_a + cv.rgb[y0:y1, x0:x1, k] * dst_a * (1 - sa_a)) / denom
        cv.a[y0:y1, x0:x1] = out_a
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def tex_pine(name="pine"):
    W = H = 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(721)
    cx, cy = 256, 250
    # woody branch structure
    for b in range(6):
        a = rng.uniform(0, 2 * pi); L = rng.uniform(100, 200)
        for s in range(30):
            t = s / 30
            draw_ellipse(cv, (cx + cos(a) * L * t) * 2, (cy + sin(a) * L * t * 0.8) * 2, 3.0, 3.0,
                         np.array([0.26, 0.18, 0.11], np.float32), 0.8)
    # needle tufts
    tufts = [(cx + rng.uniform(-90, 90), cy + rng.uniform(-100, 110)) for _ in range(9)]
    tufts += [(cx + cos(a) * rng.uniform(80, 170), cy + sin(a) * rng.uniform(60, 150)) for a in rng.uniform(0, 2 * pi, 8)]
    for (tx, ty) in tufts:
        for i in range(26):
            a = rng.uniform(0, 2 * pi)
            L = rng.uniform(20, 52)
            for s in range(14):
                t = s / 14
                x = tx + cos(a) * L * t
                y = ty + sin(a) * L * t - 6 * t * t
                r = 1.5 * (1 - t * 0.55)
                shade = 0.72 + 0.45 * (t ** 0.5)
                c = np.array([0.085, 0.17, 0.07], np.float32) * shade
                draw_ellipse(cv, x * 2, y * 2, r * 2, r * 2, np.clip(c, 0, 1), 0.95)
    # fine highlight needles
    for i in range(160):
        tx, ty = tufts[i % len(tufts)]
        a = rng.uniform(0, 2 * pi); L = rng.uniform(18, 40)
        draw_tapered_leaf(cv, tx, ty, a, L, 1.6, (0.13, 0.26, 0.09), (0.26, 0.38, 0.13), 0.8)
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def tex_bamboo_leaf(name="bamboo_leaf"):
    W = H = 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(731)
    for row in range(3):
        base_x = 90 + row * 165; base_y = 480
        for s in range(22):
            t = s / 22
            draw_ellipse(cv, (base_x + sin(t * 3) * 10) * 2, (base_y - t * 400) * 2, 1.8, 1.8,
                         np.array([0.30, 0.35, 0.15], np.float32), 0.9)
        for i in range(11):
            side = 1 if i % 2 == 0 else -1
            t = i / 11
            x = base_x + side * rng.uniform(10, 34); y = base_y - 50 - t * 350
            L = rng.uniform(48, 82); ang = rng.uniform(-0.65, 0.65) + (0.7 if side > 0 else -0.7) * rng.uniform(0.6, 1.0)
            draw_tapered_leaf(cv, x, y, ang, L, rng.uniform(6.0, 10.0),
                              (0.19, 0.29, 0.09), (0.34, 0.43, 0.16), 0.98, curve=rng.uniform(-0.1, 0.1))
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def tex_grass(name="grass"):
    W = H = 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(741)
    for i in range(260):
        base_x = 256 + rng.uniform(-185, 185); base_y = 510
        hgt = rng.uniform(90, 470); bend = rng.uniform(-110, 110)
        width = rng.uniform(2.4, 6.4)
        steps = 34
        c0 = np.array([0.15, 0.24, 0.07], np.float32)
        c1 = np.array([0.46, 0.55, 0.20], np.float32) * rng.uniform(0.82, 1.12)
        for s in range(steps):
            t = s / steps
            x = base_x + bend * t ** 1.7
            y = base_y - hgt * t
            w = width * (1 - t * 0.9)
            c = c0 * (1 - t) + c1 * t
            draw_ellipse(cv, x * 2, y * 2, max(0.8, w) * 2, 2.4, np.clip(c, 0, 1), 0.94)
        # seed head
        if rng.random() < 0.10:
            draw_ellipse(cv, (base_x + bend) * 2, (base_y - hgt) * 2, 4.5, 4.5,
                         np.array([0.62, 0.58, 0.30], np.float32), 0.8)
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def tex_fern(name="fern"):
    W = H = 256
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(751)
    for f in range(3):
        bx = 128 + (f * 30 - 30); by = 252
        tipx = bx + rng.uniform(-35, 35); tipy = 26 + rng.uniform(0, 30)
        nseg = 32
        for s in range(nseg + 1):
            t = s / nseg
            x = bx + (tipx - bx) * t + sin(t * 4.2) * 8
            y = by + (tipy - by) * t
            draw_ellipse(cv, x * 2, y * 2, 1.6, 1.6, np.array([0.20, 0.28, 0.10], np.float32), 0.9)
            if s < nseg:
                for side in (-1, 1):
                    tt = (s + 0.5) / nseg
                    L = 34 * (1 - tt * 0.85) + 4
                    ang = -0.55 * side + (0.35 if side > 0 else -0.35)
                    draw_tapered_leaf(cv, x, y, ang + (-0.35 if side > 0 else pi + 0.35), L,
                                      4.6 * (1 - tt * 0.4), (0.22, 0.33, 0.10), (0.30, 0.42, 0.14), 0.96)
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def tex_koi(name, kind="kohaku", seed=1000):
    w, h = 512, 256
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    if kind == "ogon":
        base = mix(np.array([0.97, 0.60, 0.16], np.float32), np.array([0.74, 0.30, 0.025], np.float32),
                   np.clip(v ** 1.4, 0, 1))
        # scale mosaic (arcs)
        su = np.sin((u * 96 + np.floor(v * 40) * 0.5) * 2 * pi)
        sv = np.sin((np.floor(u * 96) * 0.5 + v * 40) * 2 * pi)
        base *= (0.92 + 0.07 * (su * sv)[..., None])
        base = mix(base, np.array([1.0, 0.80, 0.38], np.float32), smoothstep(0.0, 0.4, 1 - v) * 0.22)
    else:
        base = np.ones((h, w, 3), np.float32) * np.array([0.94, 0.915, 0.865], np.float32)
        base *= (0.94 + 0.06 * v)[..., None]
        # organic patch field: low-freq fbm, biased by position
        field = fbm(w, h, 3.0, 2.2, 4, seed + 3) * 0.9 + fbm(w, h, 7.0, 4.0, 3, seed + 9) * 0.25
        field += smoothstep(0.2, 0.9, fbm(w, h, 2.0, 1.5, 3, seed + 5)) * 0.18
        red = smoothstep(0.565, 0.60, field)
        # keep white head/tail ends more often
        red *= smoothstep(0.02, 0.16, u) * smoothstep(0.02, 0.14, 1 - u)
        red = np.maximum(red, smoothstep(0.72, 0.78, fbm(w, h, 5, 4, 3, seed + 15)))
        red_col = np.array([0.76, 0.20, 0.055], np.float32)
        base = mix(base, red_col * (0.9 + 0.2 * fbm(w, h, 6, 4, 3, seed + 21))[..., None], red)
        if kind == "showa":
            black_field = fbm(w, h, 2.4, 2.0, 4, seed + 31) * 0.85 + fbm(w, h, 9, 6, 3, seed + 33) * 0.18
            black = smoothstep(0.575, 0.61, black_field)
            base = mix(base, np.array([0.035, 0.035, 0.04], np.float32), black * 0.96)
        # soft edge darkening where patches meet (sumi)
        edge = np.clip(np.gradient(red, axis=1) ** 2 + np.gradient(red, axis=0) ** 2, 0, 1)
        base *= (1 - edge[..., None] * 0.35)
        base = mix(base, np.array([0.98, 0.96, 0.92], np.float32), smoothstep(0.72, 1.0, v) * 0.4)
        scales = 0.5 + 0.5 * np.sin((u * 110 + np.floor(v * 52) * 0.5) * 2 * pi)
        base *= (0.97 + scales[..., None] * 0.04)
    save_tex(name + "_col", base, jpeg=True)
    rough_map = np.full((h, w), 0.18 if kind == "ogon" else 0.26, np.float32)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)

# =============================================================================
#  SCENE / MATERIALS / MESH ENGINE
# =============================================================================
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.unit_settings.system = "METRIC"
    sc.render.fps = 30
    # collections
    for name in ("Garden", "Preview"):
        c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
        if name not in sc.collection.children:
            sc.collection.children.link(c)
    return sc

def img_path(name):
    for ext in (".png", ".jpg"):
        p = os.path.join(TEXDIR, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)

_IMGS = {}
def get_img(name, noncolor=False):
    key = (name, noncolor)
    if key in _IMGS:
        return _IMGS[key]
    im = bpy.data.images.load(img_path(name), check_existing=True)
    im.colorspace_settings.name = "Non-Color" if noncolor else "sRGB"
    _IMGS[key] = im
    return im

MATS = {}
UVSCALE = {}

def _principled(mat):
    return mat.node_tree.nodes.get("Principled BSDF")

def make_mat(name, base=None, rough_img=None, normal_img=None, color=(0.8, 0.8, 0.8), rough=0.5,
             metal=0.0, uv=1.0, alpha_img=None, alpha_clip=False, emission=None, emission_strength=0.0,
             transmission=0.0, ior=1.45, coat=0.0, double_sided=False, spec=0.5,
             emissive_tex=False, emissive_str=0.0):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = _principled(mat)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Specular IOR Level"].default_value = spec
    if transmission:
        bsdf.inputs["Transmission Weight"].default_value = transmission
        bsdf.inputs["IOR"].default_value = ior
    if coat:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if base:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1, 1, 1)
        tc.location = (-900, 300); mp.location = (-720, 300)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = get_img(base)
        tex.location = (-520, 340)
        tex.interpolation = "Linear"
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if emissive_tex:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emissive_str
        if alpha_img is not None:
            tex2 = nt.nodes.new("ShaderNodeTexImage")
            tex2.image = get_img(alpha_img)
            tex2.location = (-520, 60)
            nt.links.new(mp.outputs["Vector"], tex2.inputs["Vector"])
            nt.links.new(tex2.outputs["Alpha"], bsdf.inputs["Alpha"])
        elif alpha_clip:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        if rough_img:
            rt = nt.nodes.new("ShaderNodeTexImage")
            rt.image = get_img(rough_img, noncolor=True)
            rt.location = (-520, -160)
            nt.links.new(mp.outputs["Vector"], rt.inputs["Vector"])
            nt.links.new(rt.outputs["Color"], bsdf.inputs["Roughness"])
        if normal_img:
            ntimg = nt.nodes.new("ShaderNodeTexImage")
            ntimg.image = get_img(normal_img, noncolor=True)
            ntimg.location = (-520, -400)
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.85
            nm.location = (-260, -400)
            nt.links.new(mp.outputs["Vector"], ntimg.inputs["Vector"])
            nt.links.new(ntimg.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    mat.use_backface_culling = not double_sided
    mat.diffuse_color = (*color, 1.0)
    UVSCALE[name] = uv
    MATS[name] = mat
    return mat

def build_materials():
    make_mat("M_wood_red", "wood_red_col", "wood_red_rough", "wood_red_nrm", color=(0.42, 0.10, 0.06),
             rough=0.4, uv=0.75, spec=0.45)
    make_mat("M_wood_dark", "wood_dark_col", "wood_dark_rough", "wood_dark_nrm", color=(0.12, 0.08, 0.06),
             rough=0.6, uv=0.8)
    make_mat("M_wood_pale", "wood_pale_col", "wood_pale_rough", "wood_pale_nrm", color=(0.45, 0.33, 0.22),
             rough=0.6, uv=0.7)
    make_mat("M_plaster", "plaster_col", "plaster_rough", "plaster_nrm", color=(0.82, 0.78, 0.68),
             rough=0.7, uv=0.5)
    make_mat("M_stone", "stone_col", "stone_rough", "stone_nrm", color=(0.4, 0.4, 0.38), rough=0.75, uv=0.55)
    make_mat("M_stone_path", "stone_path_col", "stone_path_rough", "stone_path_nrm",
             color=(0.35, 0.35, 0.32), rough=0.8, uv=0.5)
    make_mat("M_stone_moss", "stone_moss_col", "stone_moss_rough", "stone_moss_nrm",
             color=(0.32, 0.34, 0.28), rough=0.9, uv=0.5)
    make_mat("M_roof", "roof_col", "roof_rough", "roof_nrm", color=(0.10, 0.12, 0.13),
             rough=0.4, uv=1.0, spec=0.65, coat=0.25)
    make_mat("M_gold", color=(0.82, 0.60, 0.22), rough=0.24, metal=1.0)
    make_mat("M_tile_edge", color=(0.27, 0.30, 0.31), rough=0.34, metal=0.05, coat=0.35)
    make_mat("M_bronze", color=(0.35, 0.25, 0.12), rough=0.4, metal=0.9)
    make_mat("M_iron", color=(0.06, 0.06, 0.06), rough=0.5, metal=0.75)
    make_mat("M_bark", "bark_col", "bark_rough", "bark_nrm", color=(0.16, 0.11, 0.08), rough=0.85, uv=0.5)
    make_mat("M_cherry_bark", "cherry_bark_col", None, "cherry_bark_nrm", color=(0.20, 0.14, 0.10),
             rough=0.72, uv=0.6)
    make_mat("M_bamboo_stalk", "bamboo_col", None, "bamboo_nrm", color=(0.25, 0.34, 0.10), rough=0.55, uv=1.4)
    make_mat("M_moss", "moss_col", None, "moss_nrm", color=(0.22, 0.28, 0.07), rough=0.95, uv=1.1)
    make_mat("M_gravel", "gravel_col", None, "gravel_nrm", color=(0.65, 0.62, 0.55), rough=0.9, uv=0.7)
    make_mat("M_ground", "ground_col", None, "ground_nrm", color=(0.26, 0.30, 0.12), rough=0.95, uv=0.26)
    make_mat("M_petal", "petal_col", None, None, color=(1.0, 0.85, 0.9), rough=0.6, uv=1.0,
             alpha_clip=True, double_sided=True)
    make_mat("M_cherry", "cherry_col", None, None, color=(1.0, 0.85, 0.9), rough=0.7, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.32)
    make_mat("M_maple", "maple_col", None, None, color=(0.6, 0.1, 0.08), rough=0.7, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.22)
    make_mat("M_cherry2", "cherry2_col", None, None, color=(1.0, 0.85, 0.9), rough=0.7, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.30)
    make_mat("M_cherry3", "cherry3_col", None, None, color=(1.0, 0.85, 0.9), rough=0.7, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.28)
    make_mat("M_maple2", "maple2_col", None, None, color=(0.55, 0.08, 0.06), rough=0.7, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.20)
    make_mat("M_pine", "pine_col", None, None, color=(0.16, 0.24, 0.1), rough=0.8, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.10)
    make_mat("M_bamboo_leaf", "bamboo_leaf_col", None, None, color=(0.25, 0.35, 0.12), rough=0.7, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.08)
    make_mat("M_grass", "grass_col", None, None, color=(0.25, 0.35, 0.12), rough=0.9, uv=1.0,
             alpha_clip=True, double_sided=True, emissive_tex=True, emissive_str=0.11)
    make_mat("M_fern", "fern_col", None, None, color=(0.25, 0.35, 0.12), rough=0.8, uv=1.0,
             alpha_clip=True, double_sided=True)
    make_mat("M_koi_kohaku", "koi_kohaku_col", "koi_kohaku_rough", None, color=(0.9, 0.85, 0.8),
             rough=0.25, uv=1.0, coat=0.6)
    make_mat("M_koi_showa", "koi_showa_col", "koi_showa_rough", None, color=(0.9, 0.85, 0.8),
             rough=0.25, uv=1.0, coat=0.6)
    make_mat("M_koi_ogon", "koi_ogon_col", "koi_ogon_rough", None, color=(0.9, 0.6, 0.15),
             rough=0.2, metal=0.55, uv=1.0, coat=0.5)
    make_mat("M_koi_fin", color=(0.95, 0.82, 0.72), rough=0.3, transmission=0.25, alpha_clip=False,
             double_sided=True)
    make_mat("M_blossom_core", "blossom_core_col", None, "blossom_core_nrm", color=(0.95, 0.75, 0.82),
             rough=0.78, uv=1.4, emissive_tex=True, emissive_str=0.22)
    make_mat("M_maple_core", "maple_core_col", None, "maple_core_nrm", color=(0.6, 0.08, 0.06),
             rough=0.8, uv=1.2, emissive_tex=True, emissive_str=0.16)
    make_mat("M_pine_core", "pine_core_col", None, "pine_core_nrm", color=(0.14, 0.22, 0.08),
             rough=0.9, uv=1.3)
    make_mat("M_water", color=(0.055, 0.10, 0.085), rough=0.04, transmission=0.75, ior=1.333,
             double_sided=True, uv=1.0)
    make_mat("M_glow", color=(1.0, 0.78, 0.45), rough=0.5, emission=(1.0, 0.72, 0.38),
             emission_strength=1.5)
    make_mat("M_shoji", "paper_col", None, None, color=(0.9, 0.8, 0.6), rough=0.8, uv=0.8,
             emission=(1.0, 0.78, 0.45), emission_strength=0.4)
    make_mat("M_plaque", "plaque_col", None, None, color=(0.1, 0.08, 0.05), rough=0.5, uv=1.0)
    make_mat("M_rope", color=(0.52, 0.42, 0.22), rough=0.9, uv=2.0)
    make_mat("M_zen_gravel", "zen_gravel_col", None, "zen_gravel_nrm", color=(0.7, 0.67, 0.6),
             rough=0.92, uv=1.0)
    make_mat("M_forest", "forest_col", None, None, color=(0.18, 0.26, 0.24), rough=0.95, uv=1.0,
             alpha_clip=True, double_sided=True)
    make_mat("M_forest2", "forest2_col", None, None, color=(0.30, 0.38, 0.38), rough=0.95, uv=1.0,
             alpha_clip=True, double_sided=True)
    make_mat("M_streamer", color=(0.93, 0.92, 0.87), rough=0.85, double_sided=True)
    make_mat("M_foam", color=(0.78, 0.86, 0.87), rough=0.18, transmission=0.35, ior=1.33,
             double_sided=True, uv=1.0)
    make_mat("M_pondbed", color=(0.075, 0.070, 0.045), rough=0.95, uv=0.5)
    make_mat("M_waterfall", "waterfall_col", None, None, color=(0.8, 0.9, 0.92), rough=0.22,
             uv=1.0, alpha_img="waterfall_col", double_sided=True)
    make_mat("M_lily", color=(0.10, 0.24, 0.06), rough=0.55, double_sided=True, uv=1.0)
    make_mat("M_lotus", color=(0.96, 0.66, 0.74), rough=0.5, double_sided=True, uv=1.0)
    make_mat("M_soil", color=(0.16, 0.11, 0.07), rough=0.95)
    make_mat("M_mountain", color=(0.055, 0.085, 0.065), rough=1.0)
    make_mat("M_mountain_far", color=(0.14, 0.19, 0.235), rough=1.0)
    make_mat("M_mountain_mid", color=(0.09, 0.125, 0.125), rough=1.0)
    make_mat("M_distant_tree", color=(0.085, 0.125, 0.105), rough=1.0)
    make_mat("M_distant_tree2", color=(0.12, 0.16, 0.145), rough=1.0)
    make_mat("M_distant_tree3", color=(0.17, 0.21, 0.20), rough=1.0)
    make_mat("M_cloud", color=(0.9, 0.9, 0.9), rough=1.0, emission=(0.6, 0.65, 0.7), emission_strength=0.4)
    # foliage alpha settings for EEVEE/export
    for n in ("M_cherry", "M_cherry2", "M_cherry3", "M_forest", "M_forest2", "M_maple", "M_maple2", "M_pine", "M_bamboo_leaf", "M_grass", "M_fern", "M_petal"):
        m = MATS[n]
        m.blend_method = "CLIP"
        m.alpha_threshold = 0.45
        m.use_transparent_shadow = True
        m.use_backface_culling = False
    MATS["M_water"].blend_method = "BLEND"
    MATS["M_water"].use_transparent_shadow = False
    MATS["M_koi_fin"].blend_method = "BLEND"
    MATS["M_waterfall"].blend_method = "BLEND"
    MATS["M_waterfall"].use_transparent_shadow = False
    # rippled water surface for the Cycles preview (viewer overrides with its own shader)
    wmat = MATS["M_water"]
    wnt = wmat.node_tree
    wb = _principled(wmat)
    wtc = wnt.nodes.new("ShaderNodeTexCoord"); wtc.location = (-700, -300)
    wnoise = wnt.nodes.new("ShaderNodeTexNoise"); wnoise.location = (-500, -300)
    wnoise.inputs["Scale"].default_value = 38.0
    wnoise.inputs["Detail"].default_value = 3.0
    wnoise.inputs["Roughness"].default_value = 0.55
    wnoise.inputs["Distortion"].default_value = 0.35
    wbump = wnt.nodes.new("ShaderNodeBump"); wbump.location = (-280, -300)
    wbump.inputs["Strength"].default_value = 0.35
    wbump.inputs["Distance"].default_value = 0.05
    wnt.links.new(wtc.outputs["UV"], wnoise.inputs["Vector"])
    wnt.links.new(wnoise.outputs["Fac"], wbump.inputs["Height"])
    wnt.links.new(wbump.outputs["Normal"], wb.inputs["Normal"])
    wb.inputs["Transmission Weight"].default_value = 0.55
    wb.inputs["Roughness"].default_value = 0.055
    wb.inputs["Base Color"].default_value = (0.035, 0.095, 0.085, 1.0)
    MATS["M_koi_fin"].use_transparent_shadow = False
    log("materials ready", len(MATS))

# ----------------------------------------------------------------------------- vector helpers
def V3(*a):
    return np.array(a, np.float32)

def mat4(loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    m = Matrix.Translation(Vector(loc)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
    m = m @ Matrix.Diagonal((*scale, 1.0))
    return np.array(m, np.float32)

def xf(V, M):
    A = V @ M[:3, :3].T + M[:3, 3]
    return A.astype(np.float32)

def align_z(p0, p1, roll=0.0):
    p0 = Vector(p0); p1 = Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-8:
        return Matrix.Translation(p0), 1e-6
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    m = Matrix.Translation(p0) @ q.to_matrix().to_4x4()
    if roll:
        m = m @ Matrix.Rotation(roll, 4, "Z")
    return np.array(m, np.float32), L

def boy_surface_normal(a, b, c):
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-9 else np.array([0, 0, 1], np.float32)

# ----------------------------------------------------------------------------- UV helpers
def uv_box(V, F, tile=1.0, off=(0.0, 0.0)):
    """Planar box projection in local metres. Returns flat loop uv array."""
    out = []
    ox, oy = off
    for f in F:
        p = V[list(f)]
        n = boy_surface_normal(p[0], p[1], p[2]) if len(f) >= 3 else np.array([0, 0, 1])
        ax = int(np.argmax(np.abs(n)))
        if ax == 0:
            u, v = p[:, 1], p[:, 2]
        elif ax == 1:
            u, v = p[:, 0], p[:, 2]
        else:
            u, v = p[:, 0], p[:, 1]
        out.append(np.stack([u * tile + ox, v * tile + oy], -1))
    return np.concatenate(out, 0).astype(np.float32)

def uv_unit(V, F, flip=False):
    out = []
    for f in F:
        p = V[list(f)]
        if len(f) == 4:
            uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        else:
            uv = np.array([[0, 0], [1, 0], [0.5, 1]], np.float32)
        if flip:
            uv = uv[:, ::-1]
        out.append(uv)
    return np.concatenate(out, 0).astype(np.float32)

# ----------------------------------------------------------------------------- primitives (return V,F)
def p_box(size, chamfer=0.0):
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    c = min(chamfer, hx * 0.45, hy * 0.45, hz * 0.45)
    if c <= 1e-5:
        V = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                      [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], np.float32)
        F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return V, F
    # beveled box: 3 verts per corner
    V = []
    idx = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                base = len(V)
                V.append([sx * hx, sy * (hy - c), sz * (hz - c)])   # X face vertex  (Px)
                V.append([sx * (hx - c), sy * hy, sz * (hz - c)])   # Y face vertex  (Py)
                V.append([sx * (hx - c), sy * (hy - c), sz * hz])   # Z face vertex  (Pz)
                idx[(sx, sy, sz)] = base
    V = np.array(V, np.float32)
    F = []
    def vv(sx, sy, sz, which):
        return idx[(sx, sy, sz)] + which
    # 6 inset faces
    F.append((vv(-1, -1, -1, 0), vv(1, -1, -1, 0), vv(1, 1, -1, 0), vv(-1, 1, -1, 0)))  # -Z? actually z=-hz: Z verts
    # careful: Z face verts are at z=-hz for sz=-1
    F[-1] = (vv(-1, -1, -1, 2), vv(1, -1, -1, 2), vv(1, 1, -1, 2), vv(-1, 1, -1, 2))
    F.append((vv(-1, -1, 1, 2), vv(-1, 1, 1, 2), vv(1, 1, 1, 2), vv(1, -1, 1, 2)))
    F.append((vv(-1, -1, -1, 1), vv(-1, 1, -1, 1), vv(-1, 1, 1, 1), vv(-1, -1, 1, 1)))  # -Y? Y verts at y=±hy
    F.append((vv(1, -1, -1, 1), vv(1, -1, 1, 1), vv(1, 1, 1, 1), vv(1, 1, -1, 1)))
    F.append((vv(-1, -1, -1, 0), vv(-1, -1, 1, 0), vv(-1, 1, 1, 0), vv(-1, 1, -1, 0)))  # -X
    F.append((vv(1, -1, -1, 0), vv(1, 1, -1, 0), vv(1, 1, 1, 0), vv(1, -1, 1, 0)))
    # 12 edge quads
    for sx in (-1, 1):
        for sy in (-1, 1):
            # edges along z: Px(sx,sy) - Py(sx,sy)
            F.append((vv(sx, sy, -1, 0), vv(sx, sy, -1, 1), vv(sx, sy, 1, 1), vv(sx, sy, 1, 0)))
    for sx in (-1, 1):
        for sz in (-1, 1):
            # edges along y: Px(sx,sz) - Pz(sx,sz)
            F.append((vv(sx, -1, sz, 0), vv(sx, -1, sz, 2), vv(sx, 1, sz, 2), vv(sx, 1, sz, 0)))
    for sy in (-1, 1):
        for sz in (-1, 1):
            # edges along x: Py(sy,sz) - Pz(sy,sz)
            F.append((vv(-1, sy, sz, 1), vv(1, sy, sz, 1), vv(1, sy, sz, 2), vv(-1, sy, sz, 2)))
    # 8 corner triangles
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                F.append((vv(sx, sy, sz, 0), vv(sx, sy, sz, 1), vv(sx, sy, sz, 2)))
    return V, F

def p_cyl(r0, r1, h, segs=16, caps=True, uv_tile=1.0):
    V = []
    ang = np.arange(segs, dtype=np.float32) / segs * 2 * pi
    ring0 = np.stack([np.cos(ang) * r0, np.sin(ang) * r0, np.zeros(segs)], -1)
    ring1 = np.stack([np.cos(ang) * r1, np.sin(ang) * r1, np.full(segs, h)], -1)
    V = np.concatenate([ring0, ring1], 0)
    F = []
    UV = []
    uvs = ang / (2 * pi) * (2 * pi * max(r0, r1) * uv_tile)
    for i in range(segs):
        j = (i + 1) % segs
        F.append((i, j, segs + j, segs + i))
        UV.append(np.array([[uvs[i], 0], [uvs[j], 0], [uvs[j], h * uv_tile], [uvs[i], h * uv_tile]], np.float32))
    if caps:
        c0 = len(V); V = np.vstack([V, [0, 0, 0]])
        c1 = len(V); V = np.vstack([V, [0, 0, h]])
        for i in range(segs):
            j = (i + 1) % segs
            F.append((c0, j, i))
            UV.append(np.array([[0, 0], [np.cos(ang[j]) * r0, np.sin(ang[j]) * r0],
                                [np.cos(ang[i]) * r0, np.sin(ang[i]) * r0]], np.float32))
            F.append((c1, segs + i, segs + j))
            UV.append(np.array([[0, 0], [np.cos(ang[i]) * r1, np.sin(ang[i]) * r1],
                                [np.cos(ang[j]) * r1, np.sin(ang[j]) * r1]], np.float32))
    return V.astype(np.float32), F, np.concatenate(UV, 0).astype(np.float32)

def p_lathe(profile, segs=24, uv_tile=1.0):
    """profile: list of (radius, z). Closed lathe around Z."""
    V = []
    for r, z in profile:
        for i in range(segs):
            a = i / segs * 2 * pi
            V.append([cos(a) * r, sin(a) * r, z])
    V = np.array(V, np.float32)
    F = []; UV = []
    n = len(profile)
    for k in range(n - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a = k * segs + i; b = k * segs + j; c = (k + 1) * segs + j; d = (k + 1) * segs + i
            F.append((a, b, c, d))
            u0 = i / segs; u1 = j / segs
            UV.append(np.array([[u0, k], [u1, k], [u1, k + 1], [u0, k + 1]], np.float32))
    # end caps if radii not zero
    if profile[0][0] > 1e-4:
        c = len(V); V = np.vstack([V, [0, 0, profile[0][1]]])
        for i in range(segs):
            j = (i + 1) % segs
            F.append((c, j, i))
            UV.append(np.array([[0, 0], [cos(i / segs * 2 * pi), sin(i / segs * 2 * pi)],
                                [cos(j / segs * 2 * pi), sin(j / segs * 2 * pi)]], np.float32))
    if profile[-1][0] > 1e-4:
        c = len(V); V = np.vstack([V, [0, 0, profile[-1][1]]])
        for i in range(segs):
            j = (i + 1) % segs
            F.append((c, (n - 1) * segs + i, (n - 1) * segs + j))
            UV.append(np.array([[0, 0], [cos(i / segs * 2 * pi), sin(i / segs * 2 * pi)],
                                [cos(j / segs * 2 * pi), sin(j / segs * 2 * pi)]], np.float32))
    UV = np.concatenate(UV, 0) * uv_tile
    return V, F, UV

def p_uvsphere(r=1.0, segs=24, rings=16, uv_tile=1.0):
    V = []; UV = []; F = []
    for j in range(rings + 1):
        v = j / rings
        phi = v * pi
        for i in range(segs + 1):
            u = i / segs
            th = u * 2 * pi
            V.append([r * sin(phi) * cos(th), r * sin(phi) * sin(th), r * cos(phi)])
    V = np.array(V, np.float32)
    for j in range(rings):
        for i in range(segs):
            a = j * (segs + 1) + i; b = a + 1; c = a + segs + 2; d = a + segs + 1
            F.append((a, b, c, d))
            v0 = j / rings; v1 = (j + 1) / rings
            u0 = i / segs; u1 = (i + 1) / segs
            UV.append(np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.float32))
    UV = np.concatenate(UV, 0) * uv_tile
    return V, F, UV

def p_torus(Rmaj=1.0, rmin=0.1, seg_maj=32, seg_min=10, uv_tile=1.0):
    V = []; F = []; UV = []
    for i in range(seg_maj):
        a = i / seg_maj * 2 * pi
        for j in range(seg_min):
            b = j / seg_min * 2 * pi
            x = (Rmaj + rmin * cos(b)) * cos(a)
            y = (Rmaj + rmin * cos(b)) * sin(a)
            z = rmin * sin(b)
            V.append([x, y, z])
    V = np.array(V, np.float32)
    for i in range(seg_maj):
        for j in range(seg_min):
            a = i * seg_min + j
            b = ((i + 1) % seg_maj) * seg_min + j
            c = ((i + 1) % seg_maj) * seg_min + (j + 1) % seg_min
            d = i * seg_min + (j + 1) % seg_min
            F.append((a, b, c, d))
            UV.append(np.array([[i / seg_maj, j / seg_min], [(i + 1) / seg_maj, j / seg_min],
                                [(i + 1) / seg_maj, (j + 1) / seg_min], [i / seg_maj, (j + 1) / seg_min]], np.float32))
    UV = np.concatenate(UV, 0) * uv_tile
    return V, F, UV

def p_tube(points, radii, segs=8, caps=True, uv_tile=1.0):
    pts = np.asarray(points, np.float32)
    radii = np.asarray(radii, np.float32)
    n = len(pts)
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(1e-8, np.linalg.norm(tang, axis=1)[:, None])
    ref = np.array([0, 0, 1], np.float32)
    if abs(np.dot(tang[0], ref)) > 0.9:
        ref = np.array([1, 0, 0], np.float32)
    normals = []
    nrm = np.cross(tang[0], ref); nrm /= np.linalg.norm(nrm) + 1e-9
    normals.append(nrm)
    for i in range(1, n):
        # parallel transport
        prev_t = tang[i - 1]; t = tang[i]
        axis = np.cross(prev_t, t)
        s = np.linalg.norm(axis)
        if s > 1e-8:
            axis /= s
            ang = math.acos(np.clip(np.dot(prev_t, t), -1, 1))
            q = Quaternion(Vector(axis), ang)
            nrm = np.array(q @ Vector(normals[-1]), np.float32)
        nrm = nrm - t * np.dot(nrm, t)
        nrm /= np.linalg.norm(nrm) + 1e-9
        normals.append(nrm)
    normals = np.array(normals, np.float32)
    V = []; UV = []; F = []
    lengths = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    for i in range(n):
        binorm = np.cross(tang[i], normals[i])
        for j in range(segs + 1):
            a = j / segs * 2 * pi
            off = (normals[i] * cos(a) + binorm * sin(a)) * radii[i]
            V.append(pts[i] + off)
    V = np.array(V, np.float32)
    for i in range(n - 1):
        for j in range(segs):
            a = i * (segs + 1) + j
            b = a + 1
            c = a + segs + 2
            d = a + segs + 1
            F.append((a, b, c, d))
            u0 = j / segs; u1 = (j + 1) / segs
            v0 = lengths[i] * uv_tile; v1 = lengths[i + 1] * uv_tile
            UV.append(np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.float32))
    if caps:
        c0 = len(V); V = np.vstack([V, pts[0]])
        c1 = len(V); V = np.vstack([V, pts[-1]])
        for j in range(segs):
            a = j; b = j + 1
            F.append((c0, b, a))
            UV.append(np.array([[0, 0], [cos(j / segs * 2 * pi), sin(j / segs * 2 * pi)],
                                [cos((j + 1) / segs * 2 * pi), sin((j + 1) / segs * 2 * pi)]], np.float32))
            aa = (n - 1) * (segs + 1) + j; bb = aa + 1
            F.append((c1, aa, bb))
            UV.append(np.array([[0, 0], [cos(j / segs * 2 * pi), sin(j / segs * 2 * pi)],
                                [cos((j + 1) / segs * 2 * pi), sin((j + 1) / segs * 2 * pi)]], np.float32))
    return V, F, np.concatenate(UV, 0).astype(np.float32)

# ----------------------------------------------------------------------------- grid surfaces
def p_grid(fn, nu, nv, uvfn=None, close=False):
    V = np.zeros(((nu + 1) * (nv + 1), 3), np.float32)
    for j in range(nv + 1):
        for i in range(nu + 1):
            V[j * (nu + 1) + i] = fn(i / nu, j / nv)
    F = []; UV = []
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i; b = a + 1; c = a + nu + 2; d = a + nu + 1
            F.append((a, b, c, d))
            if uvfn:
                UV.append(np.array([uvfn(i / nu, j / nv), uvfn((i + 1) / nu, j / nv),
                                    uvfn((i + 1) / nu, (j + 1) / nv), uvfn(i / nu, (j + 1) / nv)], np.float32))
            else:
                UV.append(np.array([[i / nu, j / nv], [(i + 1) / nu, j / nv],
                                    [(i + 1) / nu, (j + 1) / nv], [i / nu, (j + 1) / nv]], np.float32))
    return V, F, np.concatenate(UV, 0).astype(np.float32)

# ----------------------------------------------------------------------------- accumulator
PARTS = {}
GROUPS = {}
PART_FLAGS = {}

def emit(group, matname, V, F, UV=None, M=None, matrix=True, N=None):
    key = (group, matname)
    if M is not None and matrix:
        V = xf(np.asarray(V, np.float32), M)
        if N is not None:
            N = np.asarray(N, np.float32) @ np.asarray(M, np.float32)[:3, :3].T
    V = np.asarray(V, np.float32)
    F = [tuple(int(i) for i in f) for f in F]
    if UV is None:
        UV = uv_box(V, F)
    UV = np.asarray(UV, np.float32)
    if UV.shape[0] != sum(len(f) for f in F):
        raise ValueError(f"UV mismatch {group}/{matname}: {UV.shape[0]} vs {sum(len(f) for f in F)}")
    if N is not None:
        N = np.asarray(N, np.float32)
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        N = N / np.maximum(ln, 1e-8)
    PARTS.setdefault(key, []).append((V, F, UV, N))

def emit_box(group, mat, size, loc=(0, 0, 0), rot=(0, 0, 0), chamfer=0.0, tile_off=None, col=None):
    V, F = p_box(size, chamfer)
    # orient closed convex box faces outward
    cen = np.zeros(3, np.float32)
    if chamfer > 1e-5:
        F2 = []
        for f in F:
            p = V[list(f)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if np.dot(n, p.mean(0) - cen) < 0:
                f = tuple(reversed(f))
            F2.append(f)
        F = F2
    off = (R.random() * 4, R.random() * 4) if tile_off is None else tile_off
    UV = uv_box(V, F, off=off)
    emit(group, mat, V, F, UV, mat4(loc, rot))

def emit_cyl(group, mat, r0, r1, h, loc=(0, 0, 0), rot=(0, 0, 0), segs=16, caps=True, uv_tile=1.0):
    V, F, UV = p_cyl(r0, r1, h, segs, caps, uv_tile)
    emit(group, mat, V, F, UV * 0, mat4(loc, rot)) if False else None
    emit(group, mat, V, F, UV, mat4(loc, rot))

# ----------------------------------------------------------------------------- finalize
def finalize_all(scene=None):
    scene = scene or bpy.context.scene
    coll = bpy.data.collections["Garden"]
    # (koi and light markers created before finalize must be preserved)
    objects = {}
    log("finalizing parts:", len(PARTS))
    for (group, matname), chunks in PARTS.items():
        vs = []; fs = []; uvs = []; nrm = []
        n = 0
        has_n = True
        for (V, F, UV, N) in chunks:
            vs.append(V)
            for f in F:
                fs.append(tuple(i + n for i in f))
            uvs.append(UV)
            if N is None:
                has_n = False
            else:
                nrm.append(N)
            n += len(V)
        V = np.concatenate(vs, 0)
        UV = np.concatenate(uvs, 0) * UVSCALE.get(matname, 1.0)
        name = f"{group}_{matname[2:]}" if matname.startswith("M_") else f"{group}_{matname}"
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(V.tolist(), [], fs)
        mesh.validate(verbose=False)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        coll.objects.link(obj)
        if matname in MATS:
            obj.data.materials.append(MATS[matname])
        if len(mesh.uv_layers) == 0:
            uvl = mesh.uv_layers.new(name="UVMap")
        else:
            uvl = mesh.uv_layers[0]
        # write loop UVs
        flat = UV.astype(np.float32).ravel()
        uvl.data.foreach_set("uv", flat)
        for p in mesh.polygons:
            p.use_smooth = True
        if has_n and nrm:
            try:
                NN = np.concatenate(nrm, 0).astype(np.float32)
                mesh.normals_split_custom_set_from_vertices(NN)
            except Exception as e:
                log("custom normals failed", e)
        objects[(group, matname)] = obj
        log(f"  {name:32s} v={len(V):7d} f={len(fs):7d} tris~{sum(len(f)-2 for f in fs):7d}")
    # parent by group
    for group in sorted(set(g for g, m in objects)):
        e = bpy.data.objects.get("G_" + group)
        if e is None:
            e = bpy.data.objects.new("G_" + group, None)
            coll.objects.link(e)
            e.empty_display_size = 0.5
        GROUPS[group] = e
        for (g, m), obj in objects.items():
            if g == group:
                obj.parent = e
    # smoothing
    bpy.context.view_layer.update()
    for obj in objects.values():
        if obj.name.endswith("Petal") or "_Petal" in obj.name:
            continue
        if getattr(obj.data, "has_custom_normals", False):
            continue
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        try:
            ang = 26 if ("roof" in obj.name or "Roof" in obj.name) else 40
            bpy.ops.object.shade_auto_smooth(angle=radians(ang))
        except Exception as e:
            pass
    bpy.ops.object.select_all(action="DESELECT")
    return objects

# =============================================================================
#  PREVIEW / RENDER
# =============================================================================
def setup_compositor():
    sc = bpy.context.scene
    sc.view_layers[0].use_pass_mist = True
    sc.world.mist_settings.start = 42.0
    sc.world.mist_settings.depth = 170.0
    sc.world.mist_settings.falloff = "QUADRATIC"
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers"); rl.location = (-600, 0)
    comp = nt.nodes.new("CompositorNodeComposite"); comp.location = (400, 0)
    mix = nt.nodes.new("CompositorNodeMixRGB"); mix.location = (160, 0)
    mix.blend_type = "MIX"
    fog = nt.nodes.new("CompositorNodeRGB"); fog.location = (-200, -220)
    fog.outputs[0].default_value = (0.60, 0.68, 0.76, 1.0)
    mr = nt.nodes.new("CompositorNodeMapRange"); mr.location = (-360, -60)
    try:
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 0.82
    except Exception:
        pass
    nt.links.new(rl.outputs["Mist"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(rl.outputs["Image"], mix.inputs["Color1"])
    nt.links.new(fog.outputs[0], mix.inputs["Color2"])
    nt.links.new(mix.outputs["Image"], comp.inputs["Image"])
    sc.render.use_compositing = True
    return nt

def setup_render(samples=64, res=(1400, 788)):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = -0.10
    cy = sc.cycles
    cy.samples = samples
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.max_bounces = 10
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 4
    cy.transmission_bounces = 6
    cy.transparent_max_bounces = 16
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.device = "GPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
        cy.device = "GPU"
        log("cycles GPU:", [d.name for d in prefs.devices if d.use])
    except Exception as e:
        log("GPU setup failed, CPU", e)
        cy.device = "CPU"
    sc.render.threads_mode = "AUTO"

def world_sky():
    """Art-directed gradient sky. Provides soft blue ambient as well as the visible backdrop."""
    sc = bpy.context.scene
    w = bpy.data.worlds.get("GardenWorld") or bpy.data.worlds.new("GardenWorld")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld"); out.location = (600, 0)
    bg = nt.nodes.new("ShaderNodeBackground"); bg.location = (400, 0)
    bg.inputs["Strength"].default_value = 1.0
    tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-800, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); sep.location = (-600, 100)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.location = (-420, 120)
    mr.inputs["From Min"].default_value = -0.12
    mr.inputs["From Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (-200, 120)
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.32, 0.27, 0.21, 1)
    cr.elements[1].position = 0.075
    cr.elements[1].color = (0.95, 0.78, 0.60, 1)
    e = cr.elements.new(0.16); e.color = (0.76, 0.82, 0.85, 1)
    e = cr.elements.new(0.30); e.color = (0.45, 0.62, 0.80, 1)
    e = cr.elements.new(0.55); e.color = (0.20, 0.38, 0.66, 1)
    e = cr.elements.new(1.0); e.color = (0.055, 0.14, 0.34, 1)
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w

def make_sun(collection=None):
    coll = collection or bpy.data.collections["Preview"]
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.5
    sun_data.angle = radians(3.0)
    sun_data.color = (1.0, 0.79, 0.56)
    sun = bpy.data.objects.new("Sun", sun_data)
    coll.objects.link(sun)
    sun.rotation_euler = Euler((radians(50.0), 0, radians(-38)), "XYZ")
    # fill
    fill_data = bpy.data.lights.new("Fill", type="AREA")
    fill_data.energy = 120
    fill_data.size = 18
    fill_data.color = (0.55, 0.70, 0.95)
    fill = bpy.data.objects.new("Fill", fill_data)
    coll.objects.link(fill)
    fill.location = (18, -24, 12)
    fill.rotation_euler = Euler((radians(62), 0, radians(140)), "XYZ")
    # warm facade bounce
    bd = bpy.data.lights.new("Bounce", type="AREA")
    bd.energy = 1800
    bd.size = 10
    bd.color = (1.0, 0.78, 0.58)
    bo = bpy.data.objects.new("Bounce", bd)
    coll.objects.link(bo)
    bo.location = (0, -16, 8)
    bo.rotation_euler = Euler((radians(70), 0, radians(180)), "XYZ")
    return sun, fill

def make_camera(name, loc, target, lens=32):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens
    cam_data.sensor_width = 36
    cam = bpy.data.objects.new(name, cam_data)
    bpy.data.collections["Preview"].objects.link(cam)
    cam.location = loc
    d = Vector(target) - Vector(loc)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_data.dof.use_dof = False
    return cam

def render_view(cam, path, samples=None):
    sc = bpy.context.scene
    sc.camera = cam
    if samples:
        sc.cycles.samples = samples
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    log("rendered", path)

# =============================================================================
#  SITE PLAN + TERRAIN
# =============================================================================
WORLD_HALF = 78.0
WATER_Z = -0.25
POND_C = (19.0, -12.0)
POND_RX, POND_RY = 10.5, 8.3
PLAZA_Z = 0.62
ZEN_C = (-17.0, 6.0)
ZEN_W, ZEN_H = 10.5, 7.5
ZEN_Z = 0.60
TORII = (-2.6, -31.5)
BRIDGE_C = (8.15, -20.15)

# low frequency noise fields (sampled bilinearly everywhere)
NH = 384
NF_HALF = 82.0
_N1 = fbm(NH, NH, 4.0, 4.0, 5, 3101)
_N2 = fbm(NH, NH, 11.0, 11.0, 4, 3103)
_N3 = fbm(NH, NH, 27.0, 27.0, 3, 3105)
_N1 = nrm(_N1); _N2 = nrm(_N2); _N3 = nrm(_N3)

def sample_field(G, X, Y):
    u = np.clip((X + NF_HALF) / (2 * NF_HALF) * (G.shape[1] - 1), 0, G.shape[1] - 1.001)
    v = np.clip((Y + NF_HALF) / (2 * NF_HALF) * (G.shape[0] - 1), 0, G.shape[0] - 1.001)
    x0 = np.floor(u).astype(np.int32); y0 = np.floor(v).astype(np.int32)
    fx = u - x0; fy = v - y0
    x1 = np.minimum(x0 + 1, G.shape[1] - 1); y1 = np.minimum(y0 + 1, G.shape[0] - 1)
    a = G[y0, x0] * (1 - fx) + G[y0, x1] * fx
    b = G[y1, x0] * (1 - fx) + G[y1, x1] * fx
    return a * (1 - fy) + b * fy

def pond_wobble(theta):
    return (1.0 + 0.085 * np.sin(3 * theta + 0.7) + 0.05 * np.sin(5 * theta + 2.2)
            + 0.032 * np.sin(7 * theta - 1.2) + 0.018 * np.sin(11 * theta + 0.4))

def pond_distance(X, Y):
    cx, cy = POND_C
    dx = (X - cx) / POND_RX
    dy = (Y - cy) / POND_RY
    r = np.sqrt(dx * dx + dy * dy) + 1e-9
    th = np.arctan2(dy, dx)
    wob = pond_wobble(th)
    return (r / wob - 1.0) * 9.4

STREAM_PTS = [(12.6, -16.2), (10.4, -17.9), (8.5, -19.8), (6.9, -21.9),
              (5.6, -24.2), (4.9, -26.4), (4.8, -28.6)]

def dist_to_polyline(X, Y, pts):
    best = np.full(np.shape(X), 1e9, np.float32)
    for i in range(len(pts) - 1):
        ax, ay = pts[i]; bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = np.clip(((X - ax) * vx + (Y - ay) * vy) / L2, 0, 1)
        px = ax + vx * t; py = ay + vy * t
        d = np.sqrt((X - px) ** 2 + (Y - py) ** 2)
        best = np.minimum(best, d)
    return best

def stream_param(X, Y, pts):
    # approximate distance along polyline at closest point
    best = np.full(np.shape(X), 1e9, np.float32)
    bests = np.zeros(np.shape(X), np.float32)
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    for i in range(len(pts) - 1):
        ax, ay = pts[i]; bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = np.clip(((X - ax) * vx + (Y - ay) * vy) / L2, 0, 1)
        px = ax + vx * t; py = ay + vy * t
        d = np.sqrt((X - px) ** 2 + (Y - py) ** 2)
        s = cum[i] + t * np.sqrt(L2)
        m = d < best
        best = np.where(m, d, best)
        bests = np.where(m, s, bests)
    return bests

def stream_water_z(s):
    return WATER_Z - 0.02 - 0.055 * np.maximum(0, s - 1.5)

def smooth_rect(X, Y, cx, cy, hx, hy, feather=3.0):
    dx = np.abs(X - cx) - hx
    dy = np.abs(Y - cy) - hy
    d = np.maximum(dx, dy)
    return 1.0 - smoothstep(0.0, feather, np.maximum(d, 0.0))

def env_height(X, Y):
    X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float32)
    n1 = sample_field(_N1, X, Y)
    n2 = sample_field(_N2, X, Y)
    n3 = sample_field(_N3, X, Y)
    h = PLAZA_Z + (n1 - 0.5) * 0.85 + (n2 - 0.5) * 0.30 + (n3 - 0.5) * 0.08
    # broad north rise + east ridge
    h += 2.6 * smoothstep(-2.0, 58.0, Y) * (0.55 + 0.55 * n1)
    h += 1.7 * smoothstep(22.0, 72.0, X) * (0.4 + 0.6 * n2)
    r = np.sqrt(X * X + Y * Y)
    # flat plaza
    flat = 1.0 - smoothstep(8.0, 17.0, r)
    h = h * (1 - flat) + PLAZA_Z * flat
    # zen garden terrace
    zr = smooth_rect(X, Y, ZEN_C[0], ZEN_C[1], ZEN_W / 2 + 0.6, ZEN_H / 2 + 0.6, 3.0)
    h = h * (1 - zr * 0.9) + ZEN_Z * zr * 0.9
    # waterfall hill
    hill = np.exp(-(((X - 28.5) ** 2) / 24.0 + ((Y + 1.5) ** 2) / 16.0))
    h += 2.5 * hill * (0.7 + 0.5 * n2)
    # upper pool shelf
    upool = np.exp(-(((X - 28.0) ** 2) / 6.0 + ((Y + 3.4) ** 2) / 5.0))
    h = h * (1 - upool * 0.75) + 1.42 * upool * 0.75
    # pond
    pd = pond_distance(X, Y)
    depth = smoothstep(0.0, 1.7, -pd)
    shore = smoothstep(2.8, -0.6, pd)
    target = WATER_Z - 0.10 - 1.75 * depth
    h = h * (1 - shore) + target * shore
    # stream channel
    sd = dist_to_polyline(X, Y, STREAM_PTS)
    spar = stream_param(X, Y, STREAM_PTS)
    swater = stream_water_z(spar)
    sch = smoothstep(2.6, 0.9, sd)
    starget = swater - 0.55 - 0.35 * smoothstep(0, 1.2, 1.4 - sd)
    h = h * (1 - sch) + starget * sch
    # hidden boundary berm
    edge = smoothstep(62.0, 82.0, r)
    h += edge * (2.0 + 2.5 * n1)
    return h.astype(np.float32)

# build a height cache for prop placement & walking
_HX = np.linspace(-WORLD_HALF - 2, WORLD_HALF + 2, 420, dtype=np.float32)
_HY = np.linspace(-WORLD_HALF - 2, WORLD_HALF + 2, 420, dtype=np.float32)
_HM = None
def height_cache():
    global _HM
    if _HM is None:
        XX, YY = np.meshgrid(_HX, _HY)
        _HM = env_height(XX, YY)
    return _HM

def ground_z(x, y):
    H = height_cache()
    u = np.clip((x - _HX[0]) / (_HX[-1] - _HX[0]) * (_HX.size - 1), 0, _HX.size - 1.001)
    v = np.clip((y - _HY[0]) / (_HY[-1] - _HY[0]) * (_HY.size - 1), 0, _HY.size - 1.001)
    x0 = int(u); y0 = int(v); fx = u - x0; fy = v - y0
    x1 = min(x0 + 1, _HX.size - 1); y1 = min(y0 + 1, _HY.size - 1)
    a = H[y0, x0] * (1 - fx) + H[y0, x1] * fx
    b = H[y1, x0] * (1 - fx) + H[y1, x1] * fx
    return float(a * (1 - fy) + b * fy)

def build_terrain():
    div = 264
    XS = np.linspace(-WORLD_HALF, WORLD_HALF, div + 1, dtype=np.float32)
    V = np.zeros(((div + 1) ** 2, 3), np.float32)
    XX, YY = np.meshgrid(XS, XS)
    ZZ = env_height(XX, YY)
    V[:, 0] = XX.ravel(); V[:, 1] = YY.ravel(); V[:, 2] = ZZ.ravel()
    F = []; UV = []
    for j in range(div):
        for i in range(div):
            a = j * (div + 1) + i; b = a + 1; c = a + div + 2; d = a + div + 1
            F.append((a, b, c, d))
            uv = np.array([[XS[i], XS[j]], [XS[i + 1], XS[j]], [XS[i + 1], XS[j + 1]], [XS[i], XS[j + 1]]], np.float32)
            UV.append(uv)
    emit("Terrain", "M_ground", V, F, np.concatenate(UV, 0), matrix=False)
    log("terrain built", div ** 2 * 2, "tris")
    # distant hills ring
    def dfn(u, v):
        a = u * 2 * pi
        r = 72.0 + v ** 1.7 * 250.0
        n = sample_field(_N1, np.array([np.cos(a) * r]), np.array([np.sin(a) * r]))[0]
        n2 = sample_field(_N2, np.array([np.cos(a + 1) * r]), np.array([np.sin(a + 1) * r]))[0]
        h = 1.0 + 6.0 * smoothstep(0.1, 1.0, v) * (0.5 + n) + 9.0 * (n2 ** 2) * smoothstep(0.2, 1.0, v)
        return np.array([np.cos(a) * r, np.sin(a) * r, h - 0.5], np.float32)
    Vd, Fd, UVd = p_grid(dfn, 160, 22)
    # flip winding for outward/up normals
    Fd = [tuple(reversed(f)) for f in Fd]
    emit("Distant", "M_mountain", Vd, Fd, UVd, matrix=False)

def build_water():
    # dark pond bed liner
    segs, rings = 96, 12
    V = []; F = []
    cx, cy = POND_C
    for j in range(rings + 1):
        t = j / rings
        for i in range(segs + 1):
            th = i / segs * 2 * pi
            wob = pond_wobble(th)
            x = cx + cos(th) * POND_RX * wob * t
            y = cy + sin(th) * POND_RY * wob * t
            z = min(env_height(np.array([x]), np.array([y]))[0] + 0.02, WATER_Z - 0.08)
            V.append([x, y, z])
    for j in range(rings):
        for i in range(segs):
            a = j * (segs + 1) + i; b = a + 1; c = a + segs + 2; d = a + segs + 1
            F.append((a, b, c, d))
    V = np.array(V, np.float32)
    emit("Water", "M_pondbed", V, F, uv_unit(V, F), matrix=False)
    # water surface
    segs, rings = 128, 12
    V = []; F = []; UV = []
    cx, cy = POND_C
    for j in range(rings + 1):
        t = j / rings
        for i in range(segs + 1):
            th = i / segs * 2 * pi
            rr = t * 0.985
            wob = pond_wobble(th)
            x = cx + cos(th) * POND_RX * wob * rr
            y = cy + sin(th) * POND_RY * wob * rr
            V.append([x, y, WATER_Z])
    for j in range(rings):
        for i in range(segs):
            a = j * (segs + 1) + i; b = a + 1; c = a + segs + 2; d = a + segs + 1
            F.append((a, b, c, d))
            UV.append(np.array([[V[a][0], V[a][1]], [V[b][0], V[b][1]], [V[c][0], V[c][1]], [V[d][0], V[d][1]]], np.float32))
    emit("Water", "M_water", np.array(V, np.float32), F, np.concatenate(UV, 0) * 0.1, matrix=False)
    # stream ribbon
    pts = np.array(STREAM_PTS, np.float32)
    # densify with catmull-rom
    P = catmull_rom(pts, 8)
    V = []; F = []; UV = []
    L = 0
    for k in range(len(P)):
        p = P[k]
        if k < len(P) - 1:
            d = P[k + 1] - P[k]
        else:
            d = P[k] - P[k - 1]
        n = np.array([-d[1], d[0]], np.float32); n /= np.linalg.norm(n) + 1e-9
        w = 1.85 + 0.25 * sin(k * 0.4)
        s = stream_param(np.array([p[0]]), np.array([p[1]]), STREAM_PTS)[0]
        z = float(stream_water_z(s))
        L += np.linalg.norm(d)
        for side in (-1, 1):
            V.append([p[0] + n[0] * w * side, p[1] + n[1] * w * side, z])
    for k in range(len(P) - 1):
        a = 2 * k; b = a + 1; c = a + 3; d = a + 2
        F.append((a, b, c, d))
        UV.append(np.array([[V[a][0], V[a][1]], [V[b][0], V[b][1]], [V[c][0], V[c][1]], [V[d][0], V[d][1]]], np.float32))
    emit("Water", "M_water", np.array(V, np.float32), F, np.concatenate(UV, 0) * 0.1, matrix=False)
    # (upper pool surface hidden by rocks)
    # waterfall sheet with curl
    def wfn(u, v):
        # v=0 top, v=1 bottom
        x = 26.65 + (u - 0.5) * 1.65 + 0.10 * sin(v * 3.5)
        y = -4.05 - v * 1.15 - 0.08 * sin(v * 6.0)
        z = 1.52 - v * 1.80 + 0.04 * sin(u * 6.0) * sin(v * 3.14)
        return np.array([x, y, z], np.float32)
    Vw, Fw, UVw = p_grid(wfn, 14, 18)
    emit("Water", "M_waterfall", Vw, Fw, UVw, matrix=False)
    log("water built")

def catmull_rom(pts, per_seg=8, closed=False):
    pts = np.asarray(pts, np.float32)
    if closed:
        P = np.vstack([pts[-1], pts, pts[0], pts[1]])
    else:
        P = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(len(P) - 3):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for j in range(per_seg):
            t = j / per_seg
            t2 = t * t; t3 = t2 * t
            p = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append(p)
    out.append(P[-2])
    return np.array(out, np.float32)

# ----------------------------------------------------------------------------- zen gravel texture (raked lines + rings)
ZEN_BED_W, ZEN_BED_H = ZEN_W - 0.7, ZEN_H - 0.7
ZEN_ROCKS = [(-3.0, 0.9, 0.95), (2.3, -1.15, 0.8), (0.4, 1.6, 0.6)]

def tex_zen_gravel(name="zen_gravel"):
    w, h = 1024, 768
    rng = np.random.default_rng(1701)
    u = np.arange(w)[None, :] / w
    v = np.arange(h)[:, None] / h
    # local coords in metres (-W/2..W/2, -H/2..H/2)
    lx = (u - 0.5) * ZEN_BED_W
    ly = (v - 0.5) * ZEN_BED_H
    phase = (ly + 0.04 * np.sin(lx * 1.3)) / 0.38
    ringw = np.zeros((h, w), np.float32)
    for (rx, ry, rr) in ZEN_ROCKS:
        d = np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2)
        inside = 1.0 - smoothstep(rr + 0.05, rr + 0.55, d)
        ringw += inside
        rp = d / 0.33 + 0.05 * np.sin(np.arctan2(ly - ry, lx - rx) * 9)
        phase = phase * (1 - inside) + rp * inside
    ringw = np.clip(ringw, 0, 1)
    hgt = 0.5 + 0.5 * np.cos(phase * 2 * pi)
    hgt = hgt ** 0.8
    # base pebbly gravel
    base = np.ones((h, w, 3), np.float32) * np.array([0.42, 0.40, 0.355], np.float32)
    n = fbm(w, h, 9, 7, 3, 1703)
    base *= (0.9 + n[..., None] * 0.18)
    # draw pebbles (small, sparse)
    for i in range(2600):
        cx = rng.uniform(0, w); cy = rng.uniform(0, h)
        rx = rng.uniform(2.0, 6.5); ry = rx * rng.uniform(0.6, 1.2)
        shade = rng.uniform(0.84, 1.16)
        c = np.array([0.42, 0.40, 0.355], np.float32) * shade
        x0 = max(0, int(cx - rx - 2)); x1 = min(w, int(cx + rx + 3))
        y0 = max(0, int(cy - ry - 2)); y1 = min(h, int(cy + ry + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        m = smoothstep(1.0, 0.8, np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)) * 0.85
        sh = np.clip(1.03 - (yy - cy) / (ry * 5), 0.8, 1.12)[..., None]
        base[y0:y1, x0:x1] = base[y0:y1, x0:x1] * (1 - m[..., None]) + (c * sh) * m[..., None]
    # rake shading (fake AO), plus tiny grain
    shade = 0.88 + hgt[..., None] * 0.18
    col = base * shade
    # darker border
    edge = smoothstep(0.42, 0.5, np.maximum(np.abs(u - 0.5), np.abs(v - 0.5)))
    col = mix(col, col * 0.75, edge * 0.5)
    grain = lat_noise(w, h, 1024, 768, 1705)
    col *= (0.97 + grain[..., None] * 0.06)
    hm = hgt * 0.6 + grain * 0.08 + n * 0.12
    save_tex(name + "_col", col, jpeg=True, quality=92)
    save_tex(name + "_nrm", normal_from_height(hm, 1.5), normal=True)

# =============================================================================
#  ROCKS / STONES / ZEN GARDEN
# =============================================================================
def p_rock(seed, size=(1.0, 1.0, 0.8), detail=0.42, segs=28, rings=18, facets=True):
    V, F, UV = p_uvsphere(1.0, segs, rings)
    rng = np.random.default_rng(int(seed * 977) + 7)
    off = Vector((seed * 1.731, seed * 2.417, seed * 0.913))
    for i, v in enumerate(V):
        p = Vector((float(v[0]), float(v[1]), float(v[2])))
        n1 = mnoise.noise(p * 1.45 + off)
        n2 = mnoise.noise(p * 3.6 - off * 1.7)
        n3 = mnoise.noise(p * 8.4 + off * 0.7)
        r = 1.0 + detail * n1 + detail * 0.40 * n2 + detail * 0.14 * n3
        V[i] = v * r
    # fracture planes create flat weathered facets
    if facets:
        nplanes = 3 + int(rng.integers(0, 3))
        for k in range(nplanes):
            nrm = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.35, 0.85))).normalized()
            d = rng.uniform(0.80, 0.96)
            for i in range(len(V)):
                p = Vector((float(V[i][0]), float(V[i][1]), float(V[i][2])))
                dot = p.dot(nrm)
                if dot > d:
                    V[i] = np.array(p - nrm * (dot - d), np.float32)
    V *= np.array(size, np.float32)
    V[:, 2] = np.where(V[:, 2] < 0, V[:, 2] * 0.65, V[:, 2])
    size_avg = (size[0] + size[1] + size[2]) / 3.0
    UV = UV * (2 * pi * size_avg * 0.72)
    return V.astype(np.float32), F, UV

def rock_moss(V, F, seed, size, level=0.0):
    """Return a conforming moss crust for faces on the upper surface."""
    hz = max(size[2], 0.2)
    sel = []
    for f in F:
        p = V[list(f)]
        n = boy_surface_normal(p[0], p[1], p[2])
        c = p.mean(0)
        if n[2] > 0.25 and c[2] > hz * (0.02 + level):
            # noisy edge
            if mnoise.noise(Vector((float(c[0]) * 4.0, float(c[1]) * 4.0, float(seed)))) > -0.35:
                sel.append(f)
    if not sel:
        return None
    Vm = V * 1.004
    Vm[:, 2] += 0.006
    return Vm, sel

def add_rock(group, x, y, z, size, seed, mat="M_stone", moss_caps=0, rot_z=None):
    V, F, UV = p_rock(seed, size)
    rz = R.uniform(0, 2 * pi) if rot_z is None else rot_z
    M = mat4((x, y, z), (R.uniform(-0.06, 0.06), R.uniform(-0.06, 0.06), rz))
    emit(group, mat, V, F, UV, M)
    if moss_caps:
        for k in range(moss_caps):
            m = rock_moss(V, F, seed + k * 3.1, size, level=k * 0.16)
            if m is None:
                continue
            Vm, Fm = m
            emit(group, "M_moss", Vm, Fm, uv_box(Vm, Fm, 1.3), M)

def build_rocks():
    log("rocks")
    # pond shoreline
    cx, cy = POND_C
    for i in range(54):
        th = i / 54 * 2 * pi + R.uniform(-0.04, 0.04)
        wob = pond_wobble(th)
        rr = R.uniform(0.97, 1.10)
        x = cx + cos(th) * POND_RX * wob * rr
        y = cy + sin(th) * POND_RY * wob * rr
        z = ground_z(x, y) - R.uniform(0.18, 0.45)
        s = R.uniform(0.35, 1.05)
        add_rock("Rocks", x, y, z, (s * R.uniform(0.8, 1.5), s * R.uniform(0.8, 1.35), s * R.uniform(0.5, 0.9)),
                 seed=100 + i, mat="M_stone_moss" if i % 3 == 0 else "M_stone", moss_caps=1 if i % 2 == 0 else 0)
    # second, larger rock row at the waterline
    for i in range(22):
        th = i / 22 * 2 * pi + 0.12
        wob = pond_wobble(th)
        rr = R.uniform(1.01, 1.14)
        x = cx + cos(th) * POND_RX * wob * rr
        y = cy + sin(th) * POND_RY * wob * rr
        s = R.uniform(0.7, 1.55)
        add_rock("Rocks", x, y, ground_z(x, y) - s * 0.35,
                 (s * R.uniform(0.9, 1.5), s * R.uniform(0.8, 1.3), s * R.uniform(0.6, 1.0)),
                 seed=600 + i, mat="M_stone_moss" if i % 2 else "M_stone", moss_caps=2)
    # larger feature boulders around the pond
    for i, (x, y, s) in enumerate([(10.5, -6.0, 1.8), (9.0, -14.5, 1.4), (28.0, -13.5, 2.1),
                                    (25.5, -19.5, 1.6), (19.0, -21.0, 1.2), (12.0, -2.0, 1.1)]):
        z = ground_z(x, y) - s * 0.3
        add_rock("Rocks", x, y, z, (s * 1.3, s, s * 0.7), seed=200 + i,
                 mat="M_stone_moss" if i % 2 else "M_stone", moss_caps=2)
    # waterfall cliff
    for i in range(16):
        a = R.uniform(0, 2 * pi)
        x = 27.6 + cos(a) * R.uniform(0.6, 3.4)
        y = -3.3 + sin(a) * R.uniform(0.4, 2.3)
        s = R.uniform(0.9, 2.4)
        z = ground_z(x, y) - s * 0.25 + (1.2 if y > -3.0 else 0.0)
        add_rock("Rocks", x, y, z, (s, s * R.uniform(0.7, 1.1), s * R.uniform(0.7, 1.0)),
                 seed=300 + i, mat="M_stone_moss" if i % 2 else "M_stone",
                 moss_caps=2 if i % 3 else 0)
    # zen garden feature rocks
    for i, (lx, ly, rr) in enumerate(ZEN_ROCKS):
        # local bed coords rotated by zen angle
        ang = radians(7.0)
        x = ZEN_C[0] + lx * cos(ang) - ly * sin(ang)
        y = ZEN_C[1] + lx * sin(ang) + ly * cos(ang)
        s = rr * 1.15
        V, F, UV = p_rock(400 + i, (s, s * 0.85, s * 0.8), 0.42)
        # upright standing stones
        V[:, 2] *= 1.35
        emit("Zen", "M_stone_moss", V, F, UV, mat4((x, y, ZEN_Z + 0.10), (0.04, -0.03, R.uniform(0, pi))))
        moss_cap = p_uvsphere(s * 0.55, 18, 8)
        moss_cap[0][:, 2] *= 0.16
        emit("Zen", "M_moss", moss_cap[0], moss_cap[1], moss_cap[2],
             mat4((x, y, ZEN_Z + 0.10 + s * 0.8), (0, 0, 0)))
    # waterfall lip boulder
    add_rock("Rocks", 26.55, -4.25, 1.45, (1.15, 0.75, 0.55), seed=777, mat="M_stone_moss", moss_caps=1)
    add_rock("Rocks", 26.0, -3.9, 1.6, (0.8, 0.7, 0.5), seed=778, mat="M_stone", moss_caps=1)
    # feature rocks on the southwest pond shelf
    for i, (x, y, s) in enumerate([(8.0, -18.2, 1.35), (10.2, -17.4, 1.0), (6.2, -17.2, 0.75),
                                    (9.0, -20.6, 0.8)]):
        add_rock("Rocks", x, y, ground_z(x, y) - s * 0.3, (s * 1.2, s, s * 0.8),
                 seed=780 + i, mat="M_stone_moss", moss_caps=2)
    # island boulders on the pond shelf
    for i, (x, y, s) in enumerate([(8.6, -18.7, 1.55), (7.0, -17.7, 1.05), (10.2, -19.4, 1.2),
                                    (6.6, -19.6, 0.8), (9.2, -17.0, 0.65)]):
        add_rock("Rocks", x, y, ground_z(x, y) - s * 0.3,
                 (s * 1.25, s, s * 0.85), seed=860 + i, mat="M_stone_moss", moss_caps=2)
    # stream edge rocks
    for i in range(14):
        t = i / 13
        idx = min(len(STREAM_PTS) - 2, int(t * (len(STREAM_PTS) - 1)))
        ax, ay = STREAM_PTS[idx]; bx, by = STREAM_PTS[idx + 1]
        px = ax + (bx - ax) * 0.5 + (1.2 if i % 2 else -1.2)
        py = ay + (by - ay) * 0.5 + (1.2 if i % 2 else -1.2)
        s = R.uniform(0.28, 0.65)
        add_rock("Rocks", px, py, ground_z(px, py) - s * 0.2, (s * 1.3, s, s * 0.7),
                 seed=800 + i, mat="M_stone_moss" if i % 2 else "M_stone", moss_caps=1)
    # scattered path-edge rocks
    for i in range(10):
        x = R.uniform(-14, 12); y = R.uniform(-26, 8)
        z = ground_z(x, y)
        s = R.uniform(0.25, 0.6)
        add_rock("Rocks", x, y, z - s * 0.25, (s * 1.4, s, s * 0.7), seed=500 + i, moss_caps=1)
    log("rocks done")

def p_slab(radius, seed, n=9, height=0.1, rough=0.22):
    rng = random.Random(seed)
    V = []
    ang = np.linspace(0, 2 * pi, n, endpoint=False, dtype=np.float32)
    radii = radius * (1 + np.array([rng.uniform(-rough, rough) for _ in range(n)], np.float32))
    for zz, rs in ((0.0, 1.0), (height, 0.94)):
        for i in range(n):
            a = ang[i] + rng.uniform(-0.03, 0.03)
            V.append([cos(a) * radii[i] * rs, sin(a) * radii[i] * rs, zz + (0.01 if zz else 0)])
    V = np.array(V, np.float32)
    ct = len(V); V = np.vstack([V, [0, 0, height + 0.012]])
    cb = len(V); V = np.vstack([V, [0, 0, -0.02]])
    F = []; UV = []
    for i in range(n):
        j = (i + 1) % n
        F.append((ct, i, j))
        F.append((cb, n + j, n + i))
        F.append((i, n + i, n + j, j))
    return V, F

def add_path_stones(points, group="Paths", spacing=0.82, radius=0.62, width=1.0, seed=1):
    P = catmull_rom(np.array(points, np.float32), 10)
    # resample by distance
    dists = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    total = dists[-1]
    s = 0.0; idx = 0
    rng = random.Random(seed)
    while s < total - 0.1:
        i = int(np.searchsorted(dists, s))
        i = min(i, len(P) - 1)
        p = P[i]
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        d /= np.linalg.norm(d) + 1e-9
        n = np.array([-d[1], d[0]], np.float32)
        lateral = rng.uniform(-width * 0.5, width * 0.5)
        x = p[0] + n[0] * lateral; y = p[1] + n[1] * lateral
        z = ground_z(x, y)
        r = radius * rng.uniform(0.72, 1.16)
        V, F = p_slab(r, seed=int(s * 17) + 5, n=rng.randint(7, 10), height=0.11, rough=0.24)
        M = mat4((x, y, z - 0.055), (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), rng.uniform(0, 6.28)))
        emit(group, "M_stone_path", V, F, uv_box(V, F, off=(rng.random() * 8, rng.random() * 8)), M)
        # occasional companion stone
        if rng.random() < 0.42:
            xx = x + n[0] * rng.choice([-1, 1]) * (r + 0.35)
            yy = y + n[1] * rng.choice([-1, 1]) * (r + 0.35)
            r2 = r * rng.uniform(0.5, 0.8)
            V2, F2 = p_slab(r2, seed=int(s * 11) + 9, n=8, height=0.09)
            zz = ground_z(xx, yy)
            emit(group, "M_stone_path", V2, F2,
                 uv_box(V2, F2, off=(rng.random() * 8, rng.random() * 8)),
                 mat4((xx, yy, zz - 0.045), (0, 0, rng.uniform(0, 6.28))))
        s += spacing * rng.uniform(0.9, 1.25)

def build_paths():
    main = [(-2.6, -31.0), (-2.2, -27.0), (-2.7, -23.0), (-1.6, -18.4),
            (-0.6, -13.6), (-0.2, -10.0), (0.0, -8.2)]
    add_path_stones(main, spacing=0.86, radius=0.66, width=0.55, seed=11)
    zen = [(-1.7, -18.6), (-5.5, -16.3), (-9.3, -11.8), (-11.4, -6.6), (-12.8, -1.3), (-14.8, 1.3)]
    add_path_stones(zen, spacing=0.95, radius=0.5, width=0.35, seed=23)
    pond = [(-0.7, -14.4), (2.2, -16.0), (4.6, -17.8), (6.6, -19.4)]
    add_path_stones(pond, spacing=0.9, radius=0.52, width=0.4, seed=37)
    # stones beyond bridge
    add_path_stones([(10.2, -21.0), (11.6, -22.6), (12.0, -25.0)], spacing=0.9, radius=0.48, width=0.3, seed=41)
    log("paths done")

def build_zen_garden():
    log("zen garden")
    ang = radians(7.0)
    Mz = mat4((ZEN_C[0], ZEN_C[1], 0), (0, 0, ang))
    w, h = ZEN_BED_W, ZEN_BED_H
    def fn(u, v):
        return np.array([(u - 0.5) * w, (v - 0.5) * h, ZEN_Z + 0.10], np.float32)
    V, F, UV = p_grid(fn, 6, 5, uvfn=lambda u, v: np.array([u, v], np.float32))
    emit("Zen", "M_zen_gravel", V, F, UV, Mz, matrix=True)
    # stone curb surrounding the gravel bed
    def curb_seg(lx, ly, sx, sy, rotz=0.0):
        wp = xf(np.array([[lx, ly, 0]], np.float32), Mz)[0]
        emit_box("Zen", "M_stone_path", (sx, sy, 0.18), (wp[0], wp[1], ZEN_Z + 0.07),
                 (0, 0, ang + rotz), 0.025)
    sides = [(0, h / 2 + 0.18, w + 0.7, 0.34), (0, -h / 2 - 0.18, w + 0.7, 0.34),
             (w / 2 + 0.18, 0, 0.34, h + 0.7), (-w / 2 - 0.18, 0, 0.34, h + 0.7)]
    for (x, y, sx, sy) in sides:
        if sx > sy:
            steps = max(2, int(sx / 1.35))
            for i in range(steps):
                t = (i + 0.5) / steps - 0.5
                curb_seg(x + t * sx, y, sx / steps - 0.03, sy, R.uniform(-0.015, 0.015))
        else:
            steps = max(2, int(sy / 1.35))
            for i in range(steps):
                t = (i + 0.5) / steps - 0.5
                curb_seg(x, y + t * sy, sx, sy / steps - 0.03, R.uniform(-0.015, 0.015))
    log("zen done")

def build_moss_patches():
    log("moss")
    spots = [(-11, 7), (-13, -6), (-9, 2), (6, 8), (10, 4), (23, -18), (24, -8),
             (-22, -4), (-24, 12), (2, -25), (-6, 14), (15, 3), (12, -19), (29, -14),
             (-19, -14), (4, 16), (-27, -11), (31, -3), (7, -1), (-15, 15)]
    for i, (x, y) in enumerate(spots):
        r = R.uniform(0.8, 2.2)
        V, F, UV = p_uvsphere(1.0, 20, 6)
        V[:, 2] = np.maximum(V[:, 2], 0) * 0.045
        for k in range(len(V)):
            rr = 1 + 0.18 * mnoise.noise(Vector(V[k] * 3.4 + Vector((i, 2, 5))))
            V[k, 0] *= rr; V[k, 1] *= rr
        V[:, 0] *= r * 1.3; V[:, 1] *= r
        z = ground_z(x, y) + 0.02
        emit("Moss", "M_moss", V, F, UV * 2, mat4((x, y, z), (0, 0, R.uniform(0, 6.28))))

# =============================================================================
#  FIVE STORY PAGODA
# =============================================================================
PAG = [
    dict(floor=1.55, w=7.0, h=3.25, eave=4.80, ov=2.20, rise=1.95, top=3.60, up=0.55, ribs=30, nu=120, nv=12),
    dict(floor=6.75, w=5.8, h=2.50, eave=9.25, ov=2.02, rise=1.75, top=3.15, up=0.50, ribs=26, nu=104, nv=11),
    dict(floor=11.00, w=4.9, h=2.30, eave=13.30, ov=1.86, rise=1.60, top=2.75, up=0.45, ribs=22, nu=88, nv=10),
    dict(floor=14.90, w=4.1, h=2.10, eave=17.00, ov=1.70, rise=1.45, top=2.40, up=0.40, ribs=18, nu=72, nv=10),
    dict(floor=18.45, w=3.4, h=1.95, eave=20.40, ov=1.55, rise=1.35, top=0.95, up=0.35, ribs=15, nu=60, nv=9),
]
PLAT_TOP = 1.55
PLAT_HALF = 5.9

def side_pos(side, lx, ly, z=0.0):
    a = side * pi / 2
    return (cos(a) * lx - sin(a) * ly, sin(a) * lx + cos(a) * ly, z)

def side_emit_box(group, mat, side, size, lx, ly, z, chamfer=0.0, rotz=0.0):
    x, y, _ = side_pos(side, lx, ly)
    emit_box(group, mat, size, (x, y, z), (0, 0, side * pi / 2 + rotz), chamfer)

def beam_m(group, mat, p0, p1, sx, sy, chamfer=0.0, extra=0.0):
    M, L = align_z(p0, p1)
    M2 = M @ np.array(Matrix.Translation((0, 0, L / 2)), np.float32)
    V, F = p_box((sx, sy, L + extra), chamfer)
    if chamfer > 1e-5:
        F2 = []
        for f in F:
            pp = V[list(f)]
            n = np.cross(pp[1] - pp[0], pp[2] - pp[0])
            if np.dot(n, pp.mean(0)) < 0:
                f = tuple(reversed(f))
            F2.append(f)
        F = F2
    emit(group, mat, V, F, uv_box(V, F, off=(R.random() * 5, R.random() * 5)), M2)

def add_railing(group, side, half_extent, z, height=0.78, gap=None, mat="M_wood_red", post_step=1.4):
    # railing along the perimeter of the balcony, local +Y side
    x0 = -half_extent; x1 = half_extent
    y = half_extent
    rail_top = z + height
    segs = []
    if gap:
        a0, a1 = gap
        segs = [(x0, a0), (a1, x1)] if a1 < x1 else [(x0, a0)]
    else:
        segs = [(x0, x1)]
    for (a, b) in segs:
        if b - a < 0.2:
            continue
        # top and bottom rails
        beam_m(group, mat, side_pos(side, a, y, rail_top), side_pos(side, b, y, rail_top), 0.10, 0.10, 0.008)
        beam_m(group, mat, side_pos(side, a, y, z + 0.16), side_pos(side, b, y, z + 0.16), 0.075, 0.075)
        nposts = max(2, int((b - a) / post_step) + 1)
        for i in range(nposts):
            x = a + (b - a) * i / (nposts - 1)
            emit_cyl(group, mat, 0.055, 0.05, height, loc=side_pos(side, x, y, z), rot=(0, 0, side * pi / 2 + pi / 4), segs=8)
            # gold finial on posts
            pv, pf, puv = p_uvsphere(0.045, 10, 6)
            emit(group, "M_gold", pv, pf, puv, mat4(side_pos(side, x, y, rail_top + 0.06), (0, 0, 0)))
        # balusters
        nb = max(2, int((b - a) / 0.24))
        for i in range(1, nb):
            x = a + (b - a) * i / nb
            emit_box(group, mat, (0.038, 0.038, height - 0.28), (*side_pos(side, x, y, z + 0.13),),
                     (0, 0, side * pi / 2), 0.004)
    # end posts at the gap edges / corners
    pts = [x0] + ([gap[0], gap[1]] if gap else []) + [x1]
    for x in pts:
        emit_box(group, mat, (0.13, 0.13, height + 0.08), (*side_pos(side, x, y, z + height / 2),),
                 (0, 0, side * pi / 2), 0.008)
        p = p_uvsphere(0.07, 12, 8)
        emit(group, "M_gold", p[0], p[1], p[2], mat4((*side_pos(side, x, y, rail_top + 0.12),), (0, 0, 0)))

def pagoda_platform():
    g = "Pagoda"
    # solid core
    emit_box(g, "M_stone", (11.72, 11.72, 1.35), (0, 0, 0.95), chamfer=0.02)
    # overlapping stone block cladding, 3 courses
    course_h = 0.30
    for course in range(3):
        zc = 0.58 + course_h * (course + 0.5)
        half = 5.90
        for side in range(4):
            n = 8 if course == 0 else 7
            w = (2 * half) / n
            for i in range(n):
                cx = -half + w * (i + 0.5)
                side_emit_box(g, "M_stone", side, (w - 0.008, 0.34, course_h - 0.008),
                              cx, half - 0.13, zc, 0.018)
    # top cap, flush with the cladding
    emit_box(g, "M_stone", (11.92, 11.92, 0.12), (0, 0, 1.50), chamfer=0.02)
    # paving slabs
    n = 7
    cell = 11.35 / n
    for j in range(n):
        for i in range(n):
            x = -5.675 + cell * (i + 0.5); y = -5.675 + cell * (j + 0.5)
            if abs(x) < 3.65 and abs(y) < 3.65:
                continue
            emit_box(g, "M_stone_path", (cell - 0.018, cell - 0.018, 0.07), (x, y, 1.535), chamfer=0.012)
    # front stairs (5 risers, 4.2 m wide)
    for i in range(5):
        ztop = PLAT_TOP - (i + 1) * 0.186
        y0 = -5.92 - i * 0.34
        emit_box(g, "M_stone", (4.25, 0.365, ztop - 0.28), (0, y0 - 0.1825, (ztop + 0.28) / 2), chamfer=0.025)
    # stair cheek walls
    for sx in (-1, 1):
        for i in range(5):
            ztop = PLAT_TOP - (i + 1) * 0.186 + 0.22
            y0 = -5.92 - i * 0.34
            emit_box(g, "M_stone", (0.46, 0.37, ztop - 0.30), (sx * 2.30, y0 - 0.18, (ztop + 0.30) / 2), chamfer=0.02)
    # plinth lip
    for side in range(4):
        side_emit_box(g, "M_stone", side, (11.2, 0.34, 0.22), 0, 5.80, 0.50, 0.03)

def lattice_panel(g, side, cx, cz, width, height, ywall, mat="M_wood_dark", paper=False):
    # frame
    yf = ywall - 0.06
    side_emit_box(g, mat, side, (width, 0.10, 0.10), cx, yf, cz + height / 2 + 0.03, 0.008)
    side_emit_box(g, mat, side, (width, 0.10, 0.10), cx, yf, cz - height / 2 - 0.03, 0.008)
    side_emit_box(g, mat, side, (0.10, 0.10, height + 0.16), cx - width / 2 - 0.03, yf, cz, 0.008)
    side_emit_box(g, mat, side, (0.10, 0.10, height + 0.16), cx + width / 2 + 0.03, yf, cz, 0.008)
    if paper:
        side_emit_box(g, "M_shoji", side, (width - 0.06, 0.02, height - 0.05), cx, yf - 0.10, cz)
    else:
        side_emit_box(g, "M_wood_dark", side, (width - 0.06, 0.03, height - 0.05), cx, yf - 0.10, cz)
    nb = max(3, int(width / 0.12))
    for i in range(1, nb):
        x = cx - width / 2 + width * i / nb
        if paper and i % 3 == 0:
            continue
        side_emit_box(g, mat, side, (0.032, 0.055, height), x, yf - 0.02, cz, 0.002)
    for zz in (-0.3, 0.3):
        side_emit_box(g, mat, side, (width, 0.05, 0.035), cx, yf - 0.01, cz + height * zz, 0.002)

def build_story(idx, st):
    g = "Pagoda"
    w = st["w"]; half = w / 2; floor = st["floor"]; h = st["h"]; eave = st["eave"]
    top = st.get("top")
    # main deck slab
    deck_out = half + (0.85 if idx == 0 else 0.68)
    emit_box(g, "M_wood_dark", (2 * deck_out, 2 * deck_out, 0.20), (0, 0, floor - 0.06), chamfer=0.03)
    # plank grooves on the deck edge
    if idx == 0:
        for side in range(4):
            for i in range(1, 26):
                t = -deck_out + 2 * deck_out * i / 26
                side_emit_box(g, "M_wood_dark", side, (0.018, 0.03, 0.02), t, deck_out - 0.2, floor + 0.005)
    # pencil-thin edge trim
    for side in range(4):
        side_emit_box(g, "M_wood_red", side, (2 * deck_out, 0.10, 0.10), 0, deck_out - 0.05, floor - 0.05, 0.01)
    # floor beams
    for side in range(4):
        side_emit_box(g, "M_wood_red", side, (2 * half + 0.28, 0.26, 0.30), 0, half + 0.04, floor - 0.18, 0.015)
    # columns: corners + 2 interior per side
    cpos = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            cpos.append((sx * half, sy * half))
    for side in range(4):
        for k in (-1, 1):
            lx = k * w / 6.0
            p = side_pos(side, lx, half)
            cpos.append((p[0], p[1]))
    seen = set()
    col_r = 0.175 - idx * 0.008
    for (x, y) in cpos:
        key = (round(x, 3), round(y, 3))
        if key in seen:
            continue
        seen.add(key)
        emit_cyl(g, "M_wood_red", col_r, col_r * 0.86, h - 0.35, loc=(x, y, floor + 0.05),
                 segs=18, uv_tile=0.9)
        # column base ring
        emit_cyl(g, "M_wood_dark", col_r * 1.4, col_r * 1.3, 0.10, loc=(x, y, floor + 0.02), segs=18)
    # wall panels / windows / doors per side
    for side in range(4):
        # continuous sill and head beams
        side_emit_box(g, "M_wood_red", side, (w + 0.18, 0.30, 0.26), 0, half - 0.03, floor + 0.20, 0.02)
        side_emit_box(g, "M_wood_red", side, (w + 0.18, 0.30, 0.24), 0, half - 0.03, eave - 0.55, 0.02)
        side_emit_box(g, "M_wood_red", side, (w + 0.18, 0.26, 0.16), 0, half - 0.03, floor + 0.42, 0.015)
        for bay in range(3):
            bx = -w / 3 + bay * w / 3 + w / 6
            bw = w / 3 - 0.30
            win_h = max(0.62, min(1.45, h - 1.35))
            win_z = floor + 0.70 + win_h / 2
            is_door = (side == 2 and bay == 1 and idx == 0)
            is_window = (bay != 1) or idx > 0
            if is_door:
                # recessed doorway with twin doors
                side_emit_box(g, "M_wood_dark", side, (bw + 0.06, 0.06, 2.30), bx, half - 0.16, floor + 1.25)
                for dside in (-1, 1):
                    side_emit_box(g, "M_wood_red", side, (bw / 2 - 0.05, 0.09, 2.05), bx + dside * (bw / 4 + 0.01),
                                  half - 0.11, floor + 1.16, 0.008)
                    # gold studs
                    for zz in (-0.55, 0.0, 0.55):
                        p = p_uvsphere(0.032, 8, 6)
                        wx, wy, _ = side_pos(side, bx + dside * (bw / 4 + 0.01) + dside * 0.35, half - 0.06, floor + 1.16 + zz)
                        emit(g, "M_gold", p[0], p[1], p[2], mat4((wx, wy, floor + 1.16 + zz), (0, 0, 0)))
                # transom lattice
                lattice_panel(g, side, bx, floor + 2.45, bw, 0.40, half, paper=True)
                # plaster frieze above the doorway
                side_emit_box(g, "M_plaster", side, (bw + 0.02, 0.06, 0.34), bx, half - 0.12,
                              floor + 3.80, 0.005)
            elif is_window:
                lattice_panel(g, side, bx, win_z, bw - 0.25, win_h, half, paper=(idx < 3), mat="M_wood_red")
                # plaster spandrel below the window
                side_emit_box(g, "M_plaster", side, (bw - 0.02, 0.06, 0.36), bx, half - 0.12,
                              floor + 0.52, 0.006)
                # plaster frieze above the window
                top_win = win_z + win_h / 2
                frieze_h = (eave - 0.70) - top_win
                if frieze_h > 0.08:
                    side_emit_box(g, "M_plaster", side, (bw - 0.02, 0.06, frieze_h), bx, half - 0.12,
                                  top_win + frieze_h / 2, 0.006)
            else:
                side_emit_box(g, "M_plaster", side, (bw - 0.05, 0.07, h - 1.0), bx, half - 0.12,
                              floor + (h - 1.0) / 2 + 0.55, 0.006)
                # dark timber frame around plaster
                side_emit_box(g, "M_wood_dark", side, (bw - 0.02, 0.10, 0.09), bx, half - 0.10,
                              floor + 0.62, 0.005)
    # corner posts decorative caps
    # Balcony railing
    gap = (-1.15, 1.15) if idx == 0 else None
    for side in range(4):
        add_railing(g, side, deck_out - 0.10, floor, height=0.76, gap=gap if side == 2 else None)
    # bracket sets at columns and mid-bays
    def bracket_set(x, y, z, scale=1.0):
        emit_box(g, "M_wood_red", (0.40 * scale, 0.40 * scale, 0.15), (x, y, z + 0.075), chamfer=0.01)
        emit_box(g, "M_wood_red", (1.05 * scale, 0.15 * scale, 0.14), (x, y, z + 0.22), chamfer=0.01)
        emit_box(g, "M_wood_red", (0.15 * scale, 1.05 * scale, 0.14), (x, y, z + 0.34), chamfer=0.01)
        for dx in (-0.42, 0, 0.42):
            emit_box(g, "M_wood_red", (0.13, 0.13, 0.13), (x + dx * scale, y, z + 0.10), chamfer=0.006)
        for dy in (-0.42, 0, 0.42):
            emit_box(g, "M_wood_red", (0.13, 0.13, 0.13), (x, y + dy * scale, z + 0.24), chamfer=0.006)
        emit_box(g, "M_wood_red", (0.70 * scale, 0.13, 0.12), (x, y, z + 0.44), chamfer=0.006)
        emit_box(g, "M_wood_red", (0.13, 0.70 * scale, 0.12), (x, y, z + 0.50), chamfer=0.006)
        # gold caps
        for dx in (-0.30, 0.30):
            p = p_uvsphere(0.035, 8, 6)
            emit(g, "M_gold", p[0], p[1], p[2], mat4((x + dx * scale, y, z + 0.53), (0, 0, 0)))
    bz = eave - 0.72
    for (x, y) in seen:
        bracket_set(x, y, bz)
    for side in range(4):
        for bay in range(3):
            bx = -w / 3 + bay * w / 3 + w / 6
            p = side_pos(side, bx, half - 0.12)
            bracket_set(p[0], p[1], bz - 0.02, 0.72)
    # dentil frieze under eave
    for side in range(4):
        n = int(2 * half / 0.30)
        for i in range(n):
            x = -half + (i + 0.5) * (2 * half / n)
            side_emit_box(g, "M_wood_red", side, (0.13, 0.16, 0.12), x, half - 0.05, eave - 0.20)
        # eave purlin ring
        side_emit_box(g, "M_wood_red", side, (2 * half + 0.4, 0.26, 0.26), 0, half - 0.02, eave - 0.10, 0.02)
    # corner bracket fillers
    for side in range(4):
        for sx in (-1, 1):
            side_emit_box(g, "M_wood_red", side, (0.5, 0.33, 0.25), sx * (half - 0.2), half - 0.2,
                          eave - 0.34, 0.01)

def roof_z(st, u, v):
    We = st["w"] / 2 + st["ov"]
    Wr = st["top"]
    rib = (0.5 + 0.5 * cos(u * st["ribs"] * 2 * pi)) ** 1.35
    z = st["eave"] + st["rise"] * (v ** 1.55) + st["up"] * (abs(u) ** 3.2) * ((1 - v) ** 2.0)
    z += 0.058 * rib * (0.30 + 0.70 * max(0.0, 1 - v))
    return z

def roof_xyz(st, u, v):
    We = st["w"] / 2 + st["ov"]
    Wr = st["top"]
    width = We + (Wr - We) * v
    return np.array([u * width, We + (Wr - We) * v, roof_z(st, u, v)], np.float32)

def build_roof(idx, st):
    g = "Pagoda"
    We = st["w"] / 2 + st["ov"]; Wr = st["top"]
    topz = st["eave"] + st["rise"]
    nu = st["nu"]; nv = st["nv"]
    sides = 4
    # ---- tiled roof faces
    for side in range(sides):
        Ms = mat4((0, 0, 0), (0, 0, side * pi / 2))
        V = np.zeros(((nu + 1) * (nv + 1), 3), np.float32)
        for j in range(nv + 1):
            for i in range(nu + 1):
                V[j * (nu + 1) + i] = roof_xyz(st, -1 + 2 * i / nu, j / nv)
        F = []; UV = []
        slope = sqrt((We - Wr) ** 2 + st["rise"] ** 2)
        for j in range(nv):
            for i in range(nu):
                a = j * (nu + 1) + i; b = a + 1; c = a + nu + 2; d = a + nu + 1
                F.append((a, d, c, b))
                def uvf(u, v):
                    return np.array([u * We * 0.9, v * slope * 0.9], np.float32)
                UV.append(np.array([uvf(i / nu, j / nv), uvf(i / nu, (j + 1) / nv),
                                    uvf((i + 1) / nu, (j + 1) / nv), uvf((i + 1) / nu, j / nv)], np.float32))
        emit(g, "M_roof", V, F, np.concatenate(UV, 0), Ms)
        # ---- plaster soffit (flat eave ceiling connecting wall to eave)
        nu2 = max(18, nu // 3)
        rows = 4
        Vs = []; Fs = []; UVs = []
        wall = st["w"] / 2
        for j in range(rows + 1):
            t = j / rows
            xh = wall + (We - wall) * t
            for i in range(nu2 + 1):
                u = -1 + 2 * i / nu2
                x = u * xh
                y = wall + (We - wall) * t
                z = st["eave"] + 0.10 - 0.20 * t + st["up"] * (abs(u) ** 3.2) * (t ** 2.5)
                Vs.append([x, y, z])
        Vs = np.array(Vs, np.float32)
        for j in range(rows):
            for i in range(nu2):
                a = j * (nu2 + 1) + i; b = a + 1; c = a + nu2 + 2; d = a + nu2 + 1
                Fs.append((a, d, c, b))
                UVs.append(np.array([[i / nu2, j], [i / nu2, j + 1], [(i + 1) / nu2, j + 1], [(i + 1) / nu2, j]], np.float32))
        emit(g, "M_plaster", Vs, Fs, np.concatenate(UVs, 0) * 2.0, Ms)
        # ---- rafters under the soffit
        nraft = max(8, int(2 * We / 0.34))
        for i in range(nraft):
            u = -0.985 + 1.97 * i / (nraft - 1)
            pts = []
            for k in range(5):
                t = (-0.04) + 1.00 * k / 4
                tc = np.clip(t, 0, 1)
                xh = wall + (We - wall) * tc
                y = wall + (We - wall) * t
                z = st["eave"] + 0.10 - 0.20 * t + st["up"] * (abs(u) ** 3.2) * (max(t, 0) ** 2.5) - 0.075
                pts.append([u * xh, y, z])
            pts = np.array(pts, np.float32)
            Vr, Fr, UVr = p_tube(pts, np.array([0.050, 0.049, 0.047, 0.045, 0.042], np.float32), 5, True, 1.2)
            emit(g, "M_wood_red", Vr, Fr, UVr, Ms)
        # dark beam at the wall soffit edge
        side_emit_box(g, "M_wood_dark", side, (2 * wall, 0.18, 0.16), 0, wall + 0.02,
                      st["eave"] + 0.02, 0.012)
        # ---- eave fascia band
        nf = nu
        Vf = []; Ff = []; UVf = []
        for band in range(2):
            for i in range(nf + 1):
                u = -1 + 2 * i / nf
                p = roof_xyz(st, u, 0.0)
                if band == 1:
                    p[2] -= 0.26
                    p[1] += 0.015
                else:
                    p[1] += 0.02
                Vf.append(p)
        Vf = np.array(Vf, np.float32)
        for i in range(nf):
            a = i; b = i + 1; c = nf + 1 + i + 1; d = nf + 1 + i
            Ff.append((a, b, c, d))
            UVf.append(np.array([[i / nf * 4, 0], [(i + 1) / nf * 4, 0], [(i + 1) / nf * 4, 1], [i / nf * 4, 1]], np.float32))
            # lower lip, inward facing bottom edge
        # thin gold trim line under fascia
        emit(g, "M_wood_dark", Vf, Ff, np.concatenate(UVf, 0), Ms)
        # ---- round eave end tiles
        for i in range(st["ribs"]):
            u = -1 + (i + 0.5) * 2.0 / st["ribs"]
            p = roof_xyz(st, u, 0.0)
            p[1] += 0.055; p[2] -= 0.035
            p0 = p
            p1 = p + np.array([0, 1, -0.16], np.float32) * 0.075
            M, L = align_z(p0, p1)
            Vc, Fc, UVc = p_cyl(0.135, 0.12, 0.075, 12, True, 1.0)
            emit(g, "M_tile_edge", Vc, Fc, UVc, np.array(M, np.float32))
    # ---- hip ridges and corner ornaments (global, one per corner)
    We_g = st["w"] / 2 + st["ov"]
    Wr_g = st["top"]
    for sx in (-1, 1):
        for sy in (-1, 1):
            hip_pts = []
            for k in range(9):
                v = k / 8
                wdt = We_g + (Wr_g - We_g) * v
                p = np.array([sx * wdt, sy * wdt, roof_z(st, 1.0, v) + 0.05], np.float32)
                hip_pts.append(p)
            hip_pts = np.array(hip_pts, np.float32)
            Vh, Fh, UVh = p_tube(hip_pts, np.array([0.10, 0.10, 0.095, 0.09, 0.088, 0.086, 0.085, 0.08, 0.07], np.float32), 6, True, 1.2)
            emit(g, "M_roof", Vh, Fh, UVh)
            # curved corner horn sweeping outward and up
            c = hip_pts[0]
            horn = np.array([
                [c[0], c[1], c[2] - 0.03],
                [c[0] + sx * 0.22, c[1] + sy * 0.22, c[2] + 0.12],
                [c[0] + sx * 0.40, c[1] + sy * 0.40, c[2] + 0.34],
                [c[0] + sx * 0.50, c[1] + sy * 0.50, c[2] + 0.60],
            ], np.float32)
            Vho, Fho, UVho = p_tube(horn, np.array([0.13, 0.10, 0.06, 0.015], np.float32), 7, True, 1.0)
            emit(g, "M_roof", Vho, Fho, UVho)
            pg = p_uvsphere(0.05, 10, 6)
            emit(g, "M_gold", pg[0], pg[1], pg[2], mat4(tuple(horn[-1] + np.array([0, 0, 0.02])), (0, 0, 0)))
            # decorative cap at the hip root
            Vb, Fb, UVb = p_lathe([(0.20, 0.0), (0.16, 0.06), (0.10, 0.13), (0.0, 0.17)], 10)
            emit(g, "M_tile_edge", Vb, Fb, UVb, mat4((*hip_pts[0],), (0, 0, 0)))
    # top cap / platform
    Vc, Fc = p_box((2 * Wr, 2 * Wr, 0.16))
    UVc = uv_box(Vc, Fc, 1.0)
    emit(g, "M_wood_dark", Vc, Fc, UVc, mat4((0, 0, topz - 0.11), (0, 0, 0)))
    # gold edge trim on top platform
    for side in range(4):
        a = side * pi / 2
        p0 = (-Wr, Wr - 0.03, topz - 0.02); p1 = (Wr, Wr - 0.03, topz - 0.02)
        beam_m(g, "M_gold", (cos(a) * p0[0] - sin(a) * p0[1], sin(a) * p0[0] + cos(a) * p0[1], p0[2]),
               (cos(a) * p1[0] - sin(a) * p1[1], sin(a) * p1[0] + cos(a) * p1[1], p1[2]), 0.045, 0.045)
    log(f"roof {idx} done")

def build_finial():
    g = "Pagoda"
    top = PAG[-1]["eave"] + PAG[-1]["rise"]
    zf = top
    # plinth
    emit_box(g, "M_bronze", (1.05, 1.05, 0.14), (0, 0, zf + 0.07), chamfer=0.02)
    emit_box(g, "M_bronze", (0.82, 0.82, 0.10), (0, 0, zf + 0.18), chamfer=0.02)
    # lotus base
    V, F, UV = p_lathe([(0.55, 0.0), (0.66, 0.10), (0.52, 0.17), (0.36, 0.23), (0.28, 0.31), (0.16, 0.39)], 20)
    emit(g, "M_gold", V, F, UV, mat4((0, 0, zf + 0.22), (0, 0, 0)))
    # mast
    emit_cyl(g, "M_gold", 0.10, 0.06, 4.20, loc=(0, 0, zf + 0.52), segs=14)
    # nine rings
    for i in range(9):
        z = zf + 0.95 + i * 0.315
        Rm = 0.66 - i * 0.032
        Vt, Ft, UVt = p_torus(Rm, 0.042, 28, 8)
        emit(g, "M_gold", Vt, Ft, UVt, mat4((0, 0, z), (0, 0, 0)))
        # small connector
        emit_cyl(g, "M_gold", 0.055, 0.055, 0.05, loc=(0, 0, z - 0.025), segs=10)
    # flame crown (suien): four wavy gold blades
    for k in range(4):
        a = k * pi / 2
        basep = Vector((cos(a) * 0.22, sin(a) * 0.22, zf + 3.30))
        pts = []
        for t in [0.0, 0.25, 0.45, 0.65, 0.8, 0.92, 1.0]:
            r = 0.26 + 0.28 * sin(t * pi) + 0.10 * t
            z = zf + 3.30 + t * 0.95
            pts.append(Vector((cos(a) * r, sin(a) * r, z)))
        Vf, Ff, UVf = p_tube(np.array(pts, np.float32), np.array([0.13, 0.17, 0.20, 0.17, 0.12, 0.06, 0.005], np.float32), 8, True, 1.0)
        # flatten in the radial direction
        Vf = Vf.copy()
        for i in range(len(Vf)):
            p = Vf[i]
            rv = np.array([cos(a), sin(a), 0])
            tang = np.array([-sin(a), cos(a), 0])
            c = np.array([0, 0, 0]) + rv * 0.0
            # compress perpendicular to the radial direction
            rad = np.dot(p, rv)
            p2 = p - rv * rad * 0.55
            Vf[i] = p2
        emit(g, "M_gold", Vf, Ff, UVf, mat4((0, 0, 0), (0, 0, 0)))
    # upper ring / jewel support
    Vr, Fr, UVr = p_lathe([(0.22, 0), (0.28, 0.06), (0.18, 0.14), (0.06, 0.2)], 16)
    emit(g, "M_gold", Vr, Fr, UVr, mat4((0, 0, zf + 4.22), (0, 0, 0)))
    # sacred jewel
    Vj, Fj, UVj = p_uvsphere(0.19, 20, 14)
    Vj[:, 2] *= 1.15
    emit(g, "M_gold", Vj, Fj, UVj, mat4((0, 0, zf + 4.55), (0, 0, 0)))
    emit_cyl(g, "M_gold", 0.06, 0.005, 0.22, loc=(0, 0, zf + 4.70), segs=10)
    # four small cloud plates at the base of the mast
    for k in range(4):
        a = k * pi / 2 + pi / 4
        px = cos(a) * 0.42; py = sin(a) * 0.42
        emit_box(g, "M_gold", (0.34, 0.10, 0.06), (px, py, zf + 0.66), (0, 0, a), 0.02)

def entrance_lantern():
    g = "Pagoda"
    x, y = 0.0, -4.35
    # chain
    emit_cyl(g, "M_bronze", 0.012, 0.012, 0.75, loc=(x, y, 4.55), segs=6)
    # cap
    V, F, UV = p_lathe([(0.05, 0.06), (0.28, 0.02), (0.30, 0.0), (0.20, -0.10)], 12)
    emit(g, "M_bronze", V, F, UV, mat4((x, y, 3.80), (0, 0, 0)))
    # paper body
    emit_cyl(g, "M_shoji", 0.21, 0.21, 0.44, loc=(x, y, 3.35), segs=12)
    # ribs
    for k in range(8):
        a = k * pi / 4
        emit_box(g, "M_wood_dark", (0.018, 0.018, 0.44), (x + cos(a) * 0.205, y + sin(a) * 0.205, 3.57), (0, 0, a), 0.002)
    for zz in (3.35, 3.79):
        Vt, Ft, UVt = p_torus(0.215, 0.018, 20, 6)
        emit(g, "M_wood_dark", Vt, Ft, UVt, mat4((x, y, zz), (0, 0, 0)))
    # glow core
    Vg, Fg, UVg = p_uvsphere(0.13, 12, 8)
    emit(g, "M_glow", Vg, Fg, UVg, mat4((x, y, 3.57), (0, 0, 0), (1, 1, 1.4)))
    # bottom finial
    p = p_uvsphere(0.055, 10, 6)
    emit(g, "M_gold", p[0], p[1], p[2], mat4((x, y, 3.28), (0, 0, 0)))

def build_pagoda():
    log("pagoda")
    pagoda_platform()
    for i, st in enumerate(PAG):
        build_story(i, st)
        build_roof(i, st)
    build_finial()
    entrance_lantern()
    # marker for viewer point light
    o = bpy.data.objects.new("LanternLight_Entrance", None)
    bpy.data.collections["Garden"].objects.link(o)
    o.location = (0, -4.35, 3.57)
    o.empty_display_size = 0.2
    log("pagoda done")

# =============================================================================
#  VEGETATION
# =============================================================================
def card_cluster(pos, size, rng, upright=3, horizontal=1, tilt=0.18, tall=0.88):
    """Return V,F,UV for a cluster of alpha cards at pos."""
    Vs = []; Fs = []; UVs = []
    nv = 0
    base_yaw = rng.uniform(0, 2 * pi)
    def quad(verts):
        nonlocal nv
        Vs.extend(verts)
        Fs.append((nv, nv + 1, nv + 2, nv + 3))
        UVs.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
        nv += 4
    for k in range(upright):
        yaw = base_yaw + k * pi / upright
        s = size * rng.uniform(0.82, 1.15)
        h = s * tall
        px, py = pos[0], pos[1]
        pz = pos[2]
        ca, sa = cos(yaw), sin(yaw)
        # slight lean
        tx = rng.uniform(-0.10, 0.10) * s
        ty = rng.uniform(-0.10, 0.10) * s
        ax = np.array([-sa, ca, 0], np.float32) * (s / 2)
        up = np.array([tx, ty, h], np.float32)
        c = np.array([px, py, pz], np.float32)
        quad([c - ax, c + ax, c + ax + up, c - ax + up])
    for k in range(horizontal):
        yaw = base_yaw + 0.7 + k * pi / max(1, horizontal)
        s = size * rng.uniform(0.75, 1.0)
        ca, sa = cos(yaw), sin(yaw)
        ax = np.array([ca, sa, 0], np.float32) * (s / 2)
        ay = np.array([-sa, ca, 0], np.float32) * (s / 2) * rng.uniform(0.7, 1.0)
        c = np.array([pos[0], pos[1], pos[2] + rng.uniform(-0.05, 0.15) * s], np.float32)
        quad([c - ax - ay, c + ax - ay, c + ax + ay, c - ax + ay])
    # random tilt for organic silhouette: already handled by children; add one slanted card
    if rng.random() < 0.6:
        yaw = rng.uniform(0, 2 * pi)
        ca, sa = cos(yaw), sin(yaw)
        s = size * rng.uniform(0.55, 0.85)
        ax = np.array([ca, sa, 0], np.float32) * (s / 2)
        up = np.array([rng.uniform(-0.4, 0.4) * s, rng.uniform(-0.4, 0.4) * s, s * 0.7], np.float32)
        c = np.array([pos[0], pos[1], pos[2]], np.float32)
        quad([c - ax, c + ax, c + ax + up, c - ax + up])
    return np.array(Vs, np.float32), Fs, np.concatenate(UVs, 0)


def emit_cards(group, mat, anchors, rng, upright=3, horizontal=1, tall=0.9):
    VV = []; FF = []; UU = []; off = 0
    for (p, s) in anchors:
        V, F, UV = card_cluster(p, s, rng, upright, horizontal, tall=tall)
        VV.append(V)
        for f in F:
            FF.append(tuple(i + off for i in f))
        UU.append(UV)
        off += len(V)
    if not VV:
        return
    emit(group, mat, np.concatenate(VV, 0), FF, np.concatenate(UU, 0), matrix=False)

def branch_curve(rng, start, direction, length, segs, up_bias, noise_amt, droop):
    pts = [np.array(start, np.float32)]
    d = Vector(direction).normalized()
    for i in range(segs):
        t = (i + 1) / segs
        d = d + Vector((rng.uniform(-1, 1) * noise_amt, rng.uniform(-1, 1) * noise_amt,
                        up_bias - droop * t))
        d.normalize()
        pts.append(pts[-1] + np.array(d, np.float32) * (length / segs))
    return np.array(pts, np.float32)

def rot_axis(d, angle, azim):
    d = Vector(d).normalized()
    ref = Vector((0, 0, 1)) if abs(d.z) < 0.92 else Vector((1, 0, 0))
    n1 = d.cross(ref).normalized()
    n2 = d.cross(n1).normalized()
    perp = n1 * cos(azim) + n2 * sin(azim)
    return np.array(Quaternion(perp, angle) @ d, np.float32)

TREE_CFG = {
    "cherry": dict(trunk_len=2.35, trunk_r=0.37, trunk_segs=4, limbs=4,
                   len=[3.5, 2.5, 1.55], rad=[0.17, 0.075, 0.028], spread=[58, 46, 40],
                   depth=3, up=[0.015, 0.02, 0.01, -0.03], droop=[0.02, 0.03, 0.07, 0.10],
                   noise=[0.10, 0.14, 0.20, 0.26], anchors=True),
    "maple": dict(trunk_len=1.65, trunk_r=0.21, trunk_segs=4, limbs=3,
                  len=[2.25, 1.55, 0.95], rad=[0.12, 0.055, 0.022], spread=[52, 44, 38],
                  depth=3, up=[0.02, 0.02, 0.0, -0.05], droop=[0.02, 0.05, 0.09, 0.12],
                  noise=[0.12, 0.16, 0.22, 0.28], anchors=True),
}

def add_broadleaf(kind, x, y, S, seed, lean=0.0):
    cfg = TREE_CFG[kind]
    rng = random.Random(seed)
    z = ground_z(x, y) - 0.06
    # trunk curves
    trunk_dir = np.array([lean * 0.4, rng.uniform(-0.2, 0.2), 1.0], np.float32)
    trunk_dir /= np.linalg.norm(trunk_dir)
    tpts = branch_curve(rng, (x, y, z), trunk_dir, cfg["trunk_len"] * S, cfg["trunk_segs"],
                        cfg["up"][0], cfg["noise"][0] * 0.4, 0.0)
    trad = np.linspace(cfg["trunk_r"] * S, cfg["trunk_r"] * S * 0.6, len(tpts), dtype=np.float32)
    Vt, Ft, UVt = p_tube(tpts, trad, 10, True, 0.9)
    emit("Tree_" + kind, "M_cherry_bark" if kind == "cherry" else "M_bark", Vt, Ft, UVt)
    anchors = []
    # roots
    for k in range(4):
        a = k * pi / 2 + rng.uniform(-0.5, 0.5)
        rpts = branch_curve(rng, (x, y, z + 0.08), (cos(a) * 1.4, sin(a) * 1.4, -0.15),
                            0.55 * S, 2, -0.15, 0.05, 0.0)
        rr = np.linspace(cfg["trunk_r"] * S * 0.55, 0.02, len(rpts), dtype=np.float32)
        Vr, Fr, UVr = p_tube(rpts, rr, 6, True, 0.9)
        emit("Tree_" + kind, "M_cherry_bark" if kind == "cherry" else "M_bark", Vr, Fr, UVr)
    # recursive limbs
    tip = tpts[-1]
    base_dir = Vector(trunk_dir)
    nlimbs = cfg["limbs"]
    def grow(start, d, length, radius, depth):
        segs = 4 if depth < 3 else 3
        pts = branch_curve(rng, start, d, length, segs,
                           cfg["up"][depth] * (1.2 if kind == "cherry" else 1.0),
                           cfg["noise"][depth] * 0.35, cfg["droop"][depth])
        rads = np.linspace(radius, radius * 0.55, len(pts), dtype=np.float32)
        Vb, Fb, UVb = p_tube(pts, rads, 6, True, 0.9)
        emit("Tree_" + kind, "M_cherry_bark" if kind == "cherry" else "M_bark", Vb, Fb, UVb)
        if depth >= 2 or (depth == 1 and rng.random() < 0.5):
            count = 5 if depth >= 2 else 2
            for k in range(count):
                if k == 0:
                    p = pts[-1]
                else:
                    p = pts[int(len(pts) * rng.uniform(0.35, 0.95))]
                anchors.append((tuple(p + np.array([rng.uniform(-.45, .45) * S, rng.uniform(-.45, .45) * S,
                                                     rng.uniform(-0.1, 0.4) * S], np.float32)),
                                 rng.uniform(0.5, 0.95) * S))
        if depth < cfg["depth"]:
            nchild = rng.randint(2, 3) if depth > 0 else 1
            for c in range(nchild):
                if depth == 0:
                    az = c / nlimbs * 2 * pi + rng.uniform(-0.25, 0.25)
                    nd = rot_axis(d, radians(cfg["spread"][0]) + rng.uniform(-8, 8), az)
                    L = cfg["len"][0] * S * rng.uniform(0.92, 1.10)
                    nr = cfg["rad"][0] * S
                    grow(tip, nd, L, nr, 1)
                else:
                    az = rng.uniform(0, 2 * pi)
                    nd = rot_axis(d, radians(cfg["spread"][min(depth, 2)]) + rng.uniform(-12, 12), az)
                    L = cfg["len"][min(depth, 2)] * S * rng.uniform(0.75, 1.05)
                    nr = cfg["rad"][min(depth, 2)] * S * rng.uniform(0.9, 1.1)
                    start2 = pts[-1] if c == 0 else pts[int(len(pts) * rng.uniform(0.55, 0.9))]
                    grow(start2, nd, L, nr, depth + 1)
    for c in range(nlimbs):
        az = c / nlimbs * 2 * pi + rng.uniform(-0.3, 0.3)
        nd = rot_axis(trunk_dir, radians(cfg["spread"][0]) + rng.uniform(-10, 10), az)
        grow(tip, nd, cfg["len"][0] * S * rng.uniform(0.95, 1.12), cfg["rad"][0] * S, 1)
    # leader
    grow(tip, trunk_dir, cfg["len"][0] * S * 0.95, cfg["rad"][0] * S * 0.9, 1)
    cc = (x, y, z + (4.6 * S if kind == "cherry" else 3.0 * S))
    if kind == "cherry":
        mats = ["M_cherry", "M_cherry2", "M_cherry3"]
        groups = [a for i, a in enumerate(anchors) if i % 3 == 0]
        groups2 = [a for i, a in enumerate(anchors) if i % 3 == 1]
        groups3 = [a for i, a in enumerate(anchors) if i % 3 == 2]
        emit_cards("Foliage_cherry", mats[0], groups, rng, upright=6, horizontal=1,
                   tall=0.95, center=cc, up=1.5 * S)
        emit_cards("Foliage_cherry2", mats[1], groups2, rng, upright=6, horizontal=1,
                   tall=0.95, center=cc, up=1.5 * S)
        emit_cards("Foliage_cherry3", mats[2], groups3, rng, upright=6, horizontal=1,
                   tall=0.95, center=cc, up=1.5 * S)
    else:
        a1 = [a for i, a in enumerate(anchors) if i % 2 == 0]
        a2 = [a for i, a in enumerate(anchors) if i % 2 == 1]
        emit_cards("Foliage_maple", "M_maple", a1, rng, upright=6, horizontal=1,
                   tall=0.85, center=cc, up=1.4 * S)
        emit_cards("Foliage_maple2", "M_maple2", a2, rng, upright=6, horizontal=1,
                   tall=0.85, center=cc, up=1.4 * S)
    # subtle inner shadow mass removed: cards are dense enough
    # moss at the base
    add_moss_disc(x, y, 0.8 * S, seed)
    log(f"  {kind} at ({x:.1f},{y:.1f}) anchors={len(anchors)}")

def add_moss_disc(x, y, r, seed):
    rng = random.Random(seed)
    V, F, UV = p_uvsphere(1.0, 16, 6)
    V[:, 2] = np.maximum(V[:, 2], 0) * 0.05
    for k in range(len(V)):
        rr = 1 + 0.22 * mnoise.noise(Vector(V[k] * 3.5 + Vector((seed, 1, 2))))
        V[k, 0] *= rr; V[k, 1] *= rr
    V[:, 0] *= r * 1.15; V[:, 1] *= r
    emit("Groundcover", "M_moss", V, F, UV * 1.5, mat4((x, y, ground_z(x, y) + 0.015), (0, 0, rng.uniform(0, 6))))

def add_pine(x, y, S, seed):
    rng = random.Random(seed)
    z = ground_z(x, y) - 0.05
    # gnarled trunk: strong bends
    pts = []
    d = Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 1)).normalized()
    p = Vector((x, y, z))
    for i in range(9):
        t = i / 8
        p = p + d * (0.42 * S)
        pts.append(np.array(p, np.float32))
        d = d + Vector((rng.uniform(-0.28, 0.28), rng.uniform(-0.28, 0.28), 0.08 - t * 0.22))
        d.normalize()
    pts = np.array(pts, np.float32)
    trad = np.linspace(0.26 * S, 0.10 * S, len(pts), dtype=np.float32)
    V, F, UV = p_tube(pts, trad, 8, True, 0.9)
    emit("Tree_pine", "M_bark", V, F, UV)
    pads = []
    # branches into layered pads
    for b in range(11):
        h = int(2 + b * 0.62)
        if h >= len(pts) - 1:
            break
        base = pts[h] + np.array([0, 0, 0.02])
        az = b * 2.2 + rng.uniform(-0.5, 0.5)
        L = rng.uniform(1.4, 3.3) * S
        d = Vector((cos(az), sin(az), rng.uniform(0.02, 0.16)))
        bp = [base]
        dd = d.normalized()
        for k in range(4):
            dd = dd + Vector((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0.05))
            dd.normalize()
            bp.append(bp[-1] + np.array(dd, np.float32) * (L / 4))
        bp = np.array(bp, np.float32)
        br = np.linspace(0.09 * S, 0.025 * S, len(bp), dtype=np.float32)
        Vb, Fb, UVb = p_tube(bp, br, 6, True, 0.9)
        emit("Tree_pine", "M_bark", Vb, Fb, UVb)
        # secondary twigs
        for k in range(3):
            st = bp[rng.randint(2, 4)]
            d2 = Vector((cos(az + rng.uniform(-1, 1)), sin(az + rng.uniform(-1, 1)), 0.1)).normalized()
            bp2 = np.array([st, st + np.array(d2, np.float32) * 0.7 * S], np.float32)
            V2, F2, UV2 = p_tube(bp2, np.array([0.035 * S, 0.012 * S], np.float32), 5, True, 0.9)
            emit("Tree_pine", "M_bark", V2, F2, UV2)
            pads.append((tuple(bp2[-1]), rng.uniform(0.85, 1.35) * S))
        pads.append((tuple(bp[-1] + np.array([0, 0, 0.12 * S], np.float32)), rng.uniform(1.1, 1.7) * S))
        pads.append((tuple(bp[-1] * 0.55 + bp[-2] * 0.45 + np.array([0, 0, 0.25 * S], np.float32)),
                     rng.uniform(0.8, 1.2) * S))
    # pine foliage pads: flat clusters
    rng2 = random.Random(seed + 1)
    VV = []; FF = []; UU = []; off = 0
    for (pp, s) in pads:
        for k in range(3):
            yaw = rng2.uniform(0, 2 * pi)
            ca, sa = cos(yaw), sin(yaw)
            ax = np.array([ca, sa, 0], np.float32) * (s * 0.65)
            ay = np.array([-sa, ca, 0], np.float32) * (s * 0.65)
            c = np.array(pp, np.float32) + np.array([0, 0, k * 0.10 * s], np.float32)
            Vs = np.array([c - ax - ay, c + ax - ay, c + ax + ay, c - ax + ay], np.float32)
            VV.append(Vs)
            FF.append((off, off + 1, off + 2, off + 3))
            UU.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
            off += 4
        # vertical cheeks to give thickness
        for k in range(2):
            yaw = rng2.uniform(0, 2 * pi)
            ca, sa = cos(yaw), sin(yaw)
            ax = np.array([ca, sa, 0], np.float32) * (s * 0.55)
            up = np.array([0, 0, s * 0.5], np.float32)
            c = np.array(pp, np.float32)
            Vs = np.array([c - ax, c + ax, c + ax + up, c - ax + up], np.float32)
            VV.append(Vs)
            FF.append((off, off + 1, off + 2, off + 3))
            UU.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
            off += 4
    emit("Foliage_pine", "M_pine", np.concatenate(VV, 0), FF, np.concatenate(UU, 0), matrix=False)
    for i, (pp, ss) in enumerate(pads):
        if i % 2:
            continue
        Vc, Fc, UVc = p_uvsphere(1.0, 10, 6)
        Vc[:, 0] *= ss * 0.55; Vc[:, 1] *= ss * 0.55; Vc[:, 2] *= ss * 0.22
        emit("Foliage_pine_core", "M_pine_core", Vc, Fc, UVc, mat4(pp, (0, 0, 0)))
    add_moss_disc(x, y, 0.7 * S, seed + 3)
    log(f"  pine at ({x:.1f},{y:.1f}) pads={len(pads)}")

def add_bamboo_grove(cx, cy, radius, count, seed):
    rng = random.Random(seed)
    for i in range(count):
        a = rng.uniform(0, 2 * pi); r = sqrt(rng.uniform(0, 1)) * radius
        x = cx + cos(a) * r; y = cy + sin(a) * r
        z = ground_z(x, y) - 0.03
        h = rng.uniform(4.6, 8.6)
        culm_r = rng.uniform(0.035, 0.065)
        lean = np.array([rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), 0], np.float32)
        pts = [np.array([x, y, z], np.float32)]
        n = 7
        for k in range(n):
            t = (k + 1) / n
            pts.append(np.array([x + lean[0] * h * t * t + 0.05 * sin(t * 6 + i), 
                                 y + lean[1] * h * t * t, z + h * t], np.float32))
        pts = np.array(pts, np.float32)
        rr = np.full(len(pts), culm_r, np.float32) * np.linspace(1.0, 0.55, len(pts)) ** 0.3
        V, F, UV = p_tube(pts, rr, 7, True, 1.0)
        emit("Bamboo", "M_bamboo_stalk", V, F, UV)
        # nodes
        for k in range(2, n):
            t = k / n
            p = pts[k]
            Vn, Fn, UVn = p_torus(culm_r * 1.06, 0.008, 8, 4)
            emit("Bamboo", "M_bamboo_stalk", Vn, Fn, UVn, mat4((p[0], p[1], p[2]), (0, 0, 0)))
        # leafy twigs at top
        leaves = []
        for k in range(3):
            t = rng.uniform(0.55, 0.95)
            base = pts[int(t * (len(pts) - 1))]
            az = rng.uniform(0, 2 * pi)
            tip = base + np.array([cos(az) * 0.55, sin(az) * 0.55, 0.35], np.float32)
            V2, F2, UV2 = p_tube(np.array([base, tip], np.float32), np.array([0.012, 0.004], np.float32), 4, True, 1.0)
            emit("Bamboo", "M_bamboo_stalk", V2, F2, UV2)
            leaves.append((tuple(tip), rng.uniform(1.0, 1.55)))
            leaves.append((tuple(tip + np.array([cos(az + 0.8) * 0.35, sin(az + 0.8) * 0.35, 0.1], np.float32)),
                           rng.uniform(0.8, 1.2)))
        emit_cards("Foliage_bamboo", "M_bamboo_leaf", leaves, rng, upright=2, horizontal=1, tall=0.7, center=(cx, cy, 5.0), up=1.2)
    # dark soil/moss under grove
    add_moss_disc(cx, cy, radius * 1.1, seed + 9)
    log(f"  bamboo grove at ({cx},{cy}) x{count}")

def build_vegetation():
    log("vegetation")
    cherries = [(-11.0, 8.2, 1.10, 101, 0.15), (-15.5, -11.0, 0.92, 102, -0.35),
                (11.5, 10.0, 0.92, 103, 0.1), (26.5, -19.0, 1.00, 104, -0.4),
                (-24.0, -22.0, 0.95, 105, 0.2), (3.0, -25.5, 0.80, 106, 0.05),
                (26.0, 12.0, 0.85, 107, 0.0)]
    for (x, y, s, seed, lean) in cherries:
        add_broadleaf("cherry", x, y, s, seed, lean)
    maples = [(-10.0, -1.0, 0.9, 201), (8.5, 4.2, 0.8, 202), (-20.5, 13.5, 1.0, 203),
              (16.0, -24.0, 0.85, 204), (31.0, -8.0, 0.8, 205)]
    for (x, y, s, seed) in maples:
        add_broadleaf("maple", x, y, s, seed)
    pines = [(11.5, 5.0, 0.95, 301), (-6.5, 15.0, 1.05, 302), (29.5, 2.0, 0.85, 303),
             (-17.5, -16.0, 0.9, 304), (-26.0, -4.0, 0.8, 305), (9.4, -19.0, 0.52, 306)]
    for (x, y, s, seed) in pines:
        add_pine(x, y, s, seed)
    add_bamboo_grove(-27.0, 10.0, 4.2, 38, 401)
    add_bamboo_grove(31.0, -24.0, 2.6, 16, 402)
    log("trees done")

def add_shrub(x, y, r, seed, flowering=False):
    rng = random.Random(seed)
    z = ground_z(x, y)
    # core
    V, F, UV = p_uvsphere(1.0, 14, 8)
    for i in range(len(V)):
        V[i] *= 1 + 0.15 * mnoise.noise(Vector(V[i] * 3 + Vector((seed, 2, 4))))
    V[:, 0] *= r; V[:, 1] *= r; V[:, 2] *= r * 0.7
    emit("Shrubs", "M_moss", V, F, UV, mat4((x, y, z + r * 0.55), (0, 0, 0)))
    anchors = []
    for k in range(18):
        a = rng.uniform(0, 2 * pi); rr = sqrt(rng.uniform(0, 1)) * r * 0.85
        zz = z + r * rng.uniform(0.35, 0.95)
        anchors.append(((x + cos(a) * rr, y + sin(a) * rr, zz), rng.uniform(0.5, 0.9) * r))
    emit_cards("Shrubs", "M_cherry" if flowering else "M_pine", anchors, rng, upright=2, horizontal=1, tall=0.7, center=(x, y, z + r * 0.5), up=1.0)

def build_shrubs():
    spots = [(-6.5, 6.0, 1.1, True), (6.5, 6.5, 1.0, False), (-7.0, -5.0, 0.9, True),
             (4.0, -8.0, 0.85, False), (-12.0, 2.0, 1.2, True), (-19.0, 2.0, 1.0, False),
             (9.0, -2.0, 0.8, False), (22.5, -19.5, 1.0, True), (14.0, -1.0, 0.9, True),
             (-2.0, 12.0, 1.2, False), (-22.0, 8.0, 1.0, True), (18.0, 4.0, 0.85, False),
             (3.0, 7.5, 0.8, False), (-9.5, 14.0, 1.0, True)]
    for i, (x, y, r, fl) in enumerate(spots):
        add_shrub(x, y, r, 800 + i, fl)
    log("shrubs done")

# =============================================================================
#  FOLIAGE CORE TEXTURES / MATERIALS (v2 density)
# =============================================================================
def tex_foliage_core(name, c_light, c_mid, c_dark, speck, seed):
    w = h = 256
    n = fbm(w, h, 5, 5, 4, seed)
    n2 = fbm(w, h, 14, 14, 3, seed + 3)
    n3 = lat_noise(w, h, 256, 256, seed + 5)
    t = np.clip(0.45 + (n - 0.5) * 0.7 + (n2 - 0.5) * 0.5, 0, 1)[..., None]
    base = np.array(c_dark, np.float32) * (1 - t) + np.array(c_light, np.float32) * t
    base = mix(base, np.array(c_mid, np.float32), 0.25)
    # flower speckle
    sp = smoothstep(0.80, 0.95, n3)
    base = mix(base, np.array(speck, np.float32), sp * 0.45)
    base *= (0.9 + 0.2 * n2[..., None])
    save_tex(name + "_col", np.clip(base, 0, 1), jpeg=True)
    save_tex(name + "_nrm", normal_from_height(n * 0.6 + n2 * 0.4, 1.2), normal=True)

def build_core_textures(force=False):
    if force or not os.path.exists(os.path.join(TEXDIR, "blossom_core_col.jpg")):
        tex_foliage_core("blossom_core", (0.99, 0.88, 0.92), (0.94, 0.74, 0.82), (0.86, 0.58, 0.68), (1.0, 0.97, 0.98), 1801)
    if force or not os.path.exists(os.path.join(TEXDIR, "maple_core_col.jpg")):
        tex_foliage_core("maple_core", (0.72, 0.17, 0.12), (0.50, 0.055, 0.05), (0.28, 0.02, 0.025), (0.85, 0.32, 0.10), 1803)
    if force or not os.path.exists(os.path.join(TEXDIR, "pine_core_col.jpg")):
        tex_foliage_core("pine_core", (0.19, 0.29, 0.10), (0.10, 0.18, 0.06), (0.055, 0.10, 0.04), (0.32, 0.42, 0.16), 1805)

# =============================================================================
#  RICHER FOLLIAGE (v2)
# =============================================================================
def card_cluster(pos, size, rng, upright=4, horizontal=1, tilt=0.35, tall=0.9):
    Vs = []; Fs = []; UVs = []; nv = 0
    base_yaw = rng.uniform(0, 2 * pi)
    def quad(M, w, h):
        nonlocal nv
        p = np.array(pos, np.float32)
        local = np.array([[-w / 2, 0, -h / 2], [w / 2, 0, -h / 2], [w / 2, 0, h / 2], [-w / 2, 0, h / 2]], np.float32)
        verts = local @ M[:3, :3].T + M[:3, 3] + p
        Vs.extend(verts)
        Fs.append((nv, nv + 1, nv + 2, nv + 3))
        base_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        r = rng.random()
        if r < 0.25:
            base_uv = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], np.float32)
        elif r < 0.5:
            base_uv = np.array([[1, 1], [0, 1], [0, 0], [1, 0]], np.float32)
        elif r < 0.7:
            base_uv = np.array([[0, 1], [0, 0], [1, 0], [1, 1]], np.float32)
        if rng.random() < 0.25:
            base_uv = base_uv[:, ::-1].copy()
        UVs.append(base_uv)
        nv += 4
    for k in range(upright):
        yaw = base_yaw + k * pi / max(1, upright) + rng.uniform(-0.2, 0.2)
        pitch = rng.uniform(-tilt, tilt)
        M = mat4((rng.uniform(-0.10, 0.10) * size, rng.uniform(-0.10, 0.10) * size, 0),
                 (pitch, rng.uniform(-0.2, 0.2), yaw), (1, 1, 1))
        s = size * rng.uniform(0.85, 1.12)
        quad(M, s, s * tall)
    for k in range(horizontal):
        yaw = rng.uniform(0, 2 * pi)
        pitch = rng.uniform(0.6, 1.15)
        M = mat4((rng.uniform(-0.06, 0.06) * size, rng.uniform(-0.06, 0.06) * size,
                  rng.uniform(-0.05, 0.10) * size), (pitch, 0, yaw), (1, 1, 1))
        s = size * rng.uniform(0.75, 0.98)
        quad(M, s, s * tall)
    if rng.random() < 0.4:
        M = mat4((0, 0, 0), (rng.uniform(-0.1, 0.1), 0, rng.uniform(0, pi)), (1, 1, 1))
        s = size * rng.uniform(0.6, 0.8)
        quad(M, s, s * tall)
    return np.array(Vs, np.float32), Fs, np.concatenate(UVs, 0)

def emit_cards(group, mat, anchors, rng, upright=4, horizontal=1, tall=0.9, center=None, up=1.4):
    VV = []; FF = []; UU = []; NN = []; off = 0
    for (p, s) in anchors:
        V, F, UV = card_cluster(p, s, rng, upright, horizontal, tall=tall)
        cen = np.array(center if center is not None else (p[0], p[1], p[2] - 1.0), np.float32)
        N = (V - cen) * 0.22
        N[:, 2] += up * 1.6
        N[:, 2] = np.maximum(N[:, 2], 0.5 * up)
        VV.append(V)
        NN.append(N)
        for f in F:
            FF.append(tuple(i + off for i in f))
        UU.append(UV)
        off += len(V)
    if not VV:
        return
    emit(group, mat, np.concatenate(VV, 0), FF, np.concatenate(UU, 0), matrix=False, N=np.concatenate(NN, 0))

# =============================================================================
#  TEXTURE SYSTEM (consolidated)
# =============================================================================
def draw_tapered_leaf(cv, x, y, angle, length, width, c0, c1, alpha=1.0, curve=0.0, ss=2):
    steps = max(4, int(length / 3.0))
    dxs, dys = cos(angle), sin(angle)
    for s in range(steps):
        t = s / (steps - 1)
        bend = curve * (t ** 2)
        px = x + (dxs * t - dys * bend) * length
        py = y + (dys * t + dxs * bend) * length
        w = width * (sin(np.clip(t, 0.02, 0.98) * pi) ** 0.6)
        col = np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t
        draw_ellipse(cv, px * ss, py * ss, max(0.9, w) * ss * 0.55,
                     max(1.0, length / steps * 1.7) * ss * 0.55,
                     np.clip(col, 0, 1), alpha, angle=angle)

def poly_mask(xx, yy, poly):
    inside = np.zeros(xx.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > yy) != (y2 > yy))
        xin = (x2 - x1) * (yy - y1) / np.where(np.abs(y2 - y1) < 1e-9, 1e-9, (y2 - y1)) + x1
        inside ^= cond & (xx < xin)
    return inside.astype(np.float32)

def grain_field(w, h, seed, freq=14.0, warp_amt=0.45, vertical=True):
    xs = np.arange(w, dtype=np.float32)[None, :] / w
    ys = np.arange(h, dtype=np.float32)[:, None] / h
    warp = (fbm(w, h, 4, 16, 4, seed + 5) - 0.5) * warp_amt
    if vertical:
        phase = xs * freq + warp + 0.06 * np.sin(ys * 20.0)
    else:
        phase = ys * freq + warp + 0.06 * np.sin(xs * 20.0)
    bands = 0.5 + 0.5 * np.sin(phase * 2 * pi)
    bands = bands ** 2.0
    pores = fbm(w, h, 96, 220, 2, seed + 13)
    lines = ridged(w, h, 26, 3, seed + 17)
    hgt = bands * 0.5 + (1 - pores) * 0.3 + lines * 0.2
    return bands, pores, lines, hgt

def tex_wood(name, c_dark, c_light, seed, freq=14.0, worn=0.0, rough=0.42, jpeg=True, grain=1.0):
    w = h = 512
    bands, pores, lines, hgt = grain_field(w, h, seed, freq)
    detail = fbm(w, h, 32, 90, 3, seed + 31)
    t = np.clip(0.47 + (bands - 0.5) * 0.30 * grain + (detail - 0.5) * 0.22, 0, 1)
    col = mix(c_dark, c_light, t)
    line_mask = smoothstep(0.72, 0.96, lines) * smoothstep(0.35, 0.7, 1 - bands)
    col = mix(col, c_dark * 0.72, line_mask * 0.45 * grain)
    pore_mask = smoothstep(0.70, 0.9, 1 - pores)
    col = mix(col, c_dark * 0.85, pore_mask * 0.16)
    patina = smoothstep(0.55, 0.82, fbm(w, h, 2, 4, 4, seed + 41))
    col = mix(col, c_light * 1.12 + 0.015, patina * worn)
    scratch = smoothstep(0.78, 0.97, fbm(w, h, 90, 8, 2, seed + 43))
    col += scratch[..., None] * 0.035 * worn
    rough_map = np.clip(rough + (1 - bands) * 0.10 + (detail - 0.5) * 0.12 + patina * worn * 0.08, 0.05, 1.0)
    hmap = hgt * 0.75 + detail * 0.25
    save_tex(name + "_col", col, jpeg=jpeg)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(hmap, 1.7), normal=True, jpeg=False)

def tex_gravel(name="gravel", size=512, base_col=(0.52, 0.50, 0.45), dark=0.55):
    w = h = size
    rng = np.random.default_rng(821)
    base = np.ones((h, w, 3), np.float32) * np.array(base_col, np.float32) * 0.82
    n = fbm(w, h, 6, 6, 3, 823)
    base *= (0.9 + n[..., None] * 0.2)
    cnt = 1500 if size <= 512 else 4200
    for i in range(cnt):
        cx = rng.uniform(0, w); cy = rng.uniform(0, h)
        big = rng.random() < 0.04
        rx = rng.uniform(2.2, 5.5) * (2.2 if big else 1.0)
        ry = rx * rng.uniform(0.6, 1.15)
        shade = rng.uniform(0.82, 1.12)
        c = np.array(base_col, np.float32) * shade * rng.uniform(0.94, 1.06)
        c = np.clip(c, 0, 1)
        ang = rng.uniform(0, pi)
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                x = cx + ox; y = cy + oy
                x0 = max(0, int(math.floor(x - rx - 2))); x1 = min(w, int(math.ceil(x + rx + 3)))
                y0 = max(0, int(math.floor(y - ry - 2))); y1 = min(h, int(math.ceil(y + ry + 3)))
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                dx = xx - x; dy = yy - y
                ca, sa = cos(ang), sin(ang)
                u = dx * ca + dy * sa; v = -dx * sa + dy * ca
                d = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
                m = smoothstep(1.0, 0.86, d) * 0.92
                sh = np.clip(0.9 - v / (ry * 3.0), 0.65, 1.08)[..., None]
                base[y0:y1, x0:x1] = base[y0:y1, x0:x1] * (1 - m[..., None]) + (c * sh) * m[..., None]
    save_tex(name + "_col", base, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(base.mean(axis=2), 0.7), normal=True)

def tex_ground(name="ground"):
    w = h = 1024
    green_d = np.array([0.10, 0.145, 0.045], np.float32)
    green_m = np.array([0.22, 0.30, 0.10], np.float32)
    green_l = np.array([0.38, 0.44, 0.18], np.float32)
    soil = np.array([0.26, 0.19, 0.105], np.float32)
    dry = np.array([0.46, 0.39, 0.21], np.float32)
    n1 = fbm(w, h, 5, 5, 5, 901)
    n2 = fbm(w, h, 22, 22, 4, 903)
    patch = smoothstep(0.52, 0.78, fbm(w, h, 3, 3, 4, 905))
    soil_mask = smoothstep(0.63, 0.9, fbm(w, h, 8, 8, 4, 907)) * 0.6
    dry_mask = smoothstep(0.62, 0.85, fbm(w, h, 5, 10, 4, 909)) * 0.45
    blades = lat_noise(w, h, 512, 512, 911)
    fine = lat_noise(w, h, 1024, 1024, 912)
    col = mix(green_d, green_m, np.clip(0.35 + n1 * 0.7, 0, 1))
    col = mix(col, green_l, smoothstep(0.55, 0.9, n2) * 0.35)
    col = mix(col, soil, soil_mask * 0.7)
    col = mix(col, dry, dry_mask * (0.35 + patch * 0.65))
    col *= (0.86 + blades[..., None] * 0.26)
    moss = smoothstep(0.55, 0.75, fbm(w, h, 7, 7, 4, 915)) * (1 - dry_mask)
    col = mix(col, np.array([0.16, 0.24, 0.055], np.float32), moss * 0.5)
    leaf = smoothstep(0.9, 0.985, lat_noise(w, h, 320, 320, 917))
    col = mix(col, np.array([0.55, 0.28, 0.10], np.float32), leaf * 0.55)
    col += (blades ** 6)[..., None] * 0.09
    col += fine[..., None] * 0.015
    save_tex(name + "_col", col, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(n2 * 0.55 + blades * 0.45, 1.0), normal=True)

def tex_bark(name="bark"):
    w = h = 512
    ys = np.arange(h)[:, None] / h
    n = fbm(w, h, 4, 9, 5, 801)
    ridges = ridged(w, h, 9, 4, 803)
    vertical = 0.5 + 0.5 * np.sin((ys * 7.0 + (ridges - 0.5) * 2.2) * 2 * pi)
    cracks = smoothstep(0.65, 0.95, ridges) * smoothstep(0.35, 0.7, fbm(w, h, 6, 20, 3, 805))
    col = mix(np.array([0.075, 0.055, 0.042], np.float32), np.array([0.26, 0.20, 0.15], np.float32),
              np.clip(0.25 + n * 0.55 + vertical * 0.12, 0, 1))
    col = mix(col, np.array([0.34, 0.29, 0.23], np.float32), smoothstep(0.72, 0.95, ridges) * 0.3)
    col = mix(col, np.array([0.03, 0.025, 0.02], np.float32), cracks * 0.7)
    rough_map = np.clip(0.78 + (n - 0.5) * 0.15, 0.4, 1.0)
    hgt = vertical * 0.35 + ridges * 0.5 - cracks * 0.4 + n * 0.15
    save_tex(name + "_col", col, jpeg=True)
    save_tex(name + "_rough", np.repeat(rough_map[..., None], 3, 2), srgb=False, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(hgt, 2.6), normal=True)

def tex_cherry_bark(name="cherry_bark"):
    w = h = 512
    ys = np.arange(h)[:, None] / h
    n = fbm(w, h, 5, 5, 5, 811)
    latte = 0.5 + 0.5 * np.sin((ys * 34 + (n - 0.5) * 1.4) * 2 * pi)
    lent = smoothstep(0.72, 0.98, latte) * smoothstep(0.3, 0.8, fbm(w, h, 8, 8, 3, 813))
    base = mix(np.array([0.15, 0.105, 0.08], np.float32), np.array([0.31, 0.24, 0.19], np.float32),
               np.clip(0.22 + n * 0.55 + lent * 0.3, 0, 1))
    base = mix(base, np.array([0.44, 0.37, 0.31], np.float32), lent * 0.55)
    fine = lat_noise(w, h, 300, 300, 817)
    base *= (0.95 + fine[..., None] * 0.09)
    save_tex(name + "_col", base, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(lent * 0.6 + n * 0.4, 1.6), normal=True)

def tex_petal(name="petal"):
    W = 128
    cv = Canvas(W, W, ss=2)
    draw_petal(cv, cv.w / 2, cv.h / 2, cv.w * 0.42, -pi * 0.25, (1.0, 0.90, 0.93), 1.0,
               edge_color=(1.0, 0.98, 0.99), shade=0.1)
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def tex_paper(name="paper"):
    w = h = 256
    n = fbm(w, h, 8, 8, 3, 950)
    fine = lat_noise(w, h, 128, 128, 951)
    base = mix(np.array([0.88, 0.76, 0.53], np.float32), np.array([0.96, 0.88, 0.68], np.float32),
               np.clip(0.4 + n * 0.5 + (fine - 0.5) * 0.2, 0, 1))
    save_tex(name + "_col", base, jpeg=True)

def tex_plaque(name="plaque"):
    w, h = 256, 384
    base = np.zeros((h, w, 3), np.float32)
    base[:] = np.array([0.06, 0.055, 0.05], np.float32)
    border = 14
    base[:border] = base[-border:] = np.array([0.55, 0.42, 0.16], np.float32)
    base[:, :border] = base[:, -border:] = np.array([0.55, 0.42, 0.16], np.float32)
    rng = np.random.default_rng(960)
    for k in range(3):
        cy = int(h * (0.22 + k * 0.27)); cx = w // 2
        for s in range(5):
            x0 = cx + rng.integers(-55, 55); y0 = cy + rng.integers(-35, 35)
            x1 = cx + rng.integers(-55, 55); y1 = cy + rng.integers(-35, 35)
            for t in range(20):
                tt = t / 20
                px = int(x0 + (x1 - x0) * tt); py = int(y0 + (y1 - y0) * tt)
                rr = rng.integers(1, 4)
                yy0 = max(0, py - rr); yy1 = min(h, py + rr + 1)
                xx0 = max(0, px - rr); xx1 = min(w, px + rr + 1)
                base[yy0:yy1, xx0:xx1] = np.array([0.72, 0.56, 0.22], np.float32)
    save_tex(name + "_col", base, jpeg=True, quality=94)

def tex_moss(name="moss"):
    w = h = 512
    n = fbm(w, h, 5, 5, 5, 921)
    dots = lat_noise(w, h, 220, 220, 923)
    n2 = fbm(w, h, 20, 20, 3, 925)
    col = mix(np.array([0.10, 0.15, 0.035], np.float32), np.array([0.33, 0.42, 0.12], np.float32),
              np.clip(0.25 + n * 0.7 + (n2 - 0.5) * 0.4, 0, 1))
    col = mix(col, np.array([0.14, 0.22, 0.05], np.float32), smoothstep(0.6, 0.9, 1.0 - dots) * 0.3)
    col += smoothstep(0.8, 1.0, dots)[..., None] * 0.07
    save_tex(name + "_col", col, jpeg=True)
    save_tex(name + "_nrm", normal_from_height(n * 0.6 + dots * 0.4, 1.8), normal=True)

def tex_forest(name="forest", seed=1901, haze=0.0):
    W, H = 1024, 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(seed)
    def dark(c, k=1.0):
        return tuple(min(1, x * k) for x in c)
    def broadleaf(cx, base, ht, col, alpha=1.0, spread=1.0):
        # trunk
        for k in range(26):
            t = k / 26
            draw_ellipse(cv, cx * 2, (base - ht * t * 0.62) * 2, 4.5, 4.5,
                         np.array(dark(col, 0.75), np.float32), 0.85 * alpha)
        # crown: many overlapping leafy masses
        for k in range(56):
            a = rng.uniform(0, 2 * pi); rr = sqrt(rng.uniform(0, 1)) * ht * 0.28 * spread
            yy = base - ht * rng.uniform(0.52, 0.98)
            rr2 = rng.uniform(8, 26) * (1.0 + 0.4 * (ht / 420))
            draw_ellipse(cv, (cx + cos(a) * rr) * 2, (yy + sin(a) * rr * 0.7) * 2,
                         rr2 * 2, rr2 * 0.85 * 2,
                         np.array(dark(col, rng.uniform(0.82, 1.16)), np.float32), 0.92 * alpha)
    def conifer(cx, base, ht, col, alpha=1.0):
        for k in range(11):
            t = k / 11
            yy = base - ht * (0.25 + 0.72 * t)
            rr = ht * 0.17 * (1 - t * 0.82) + 3
            for s in (-1, 1):
                draw_ellipse(cv, (cx + s * rr * 0.35) * 2, (yy + rng.uniform(-9, 9)) * 2,
                             rr * 2, rr * 0.8 * 2, np.array(dark(col, rng.uniform(0.85, 1.1)), np.float32), 0.93 * alpha)
        draw_ellipse(cv, cx * 2, (base - ht) * 2, 5, 12, np.array(dark(col, 1.1), np.float32), alpha)
    layers = [(0.20, 150, 340, (0.15, 0.22, 0.20), 0.85),
              (0.5, 110, 300, (0.09, 0.16, 0.14), 0.95),
              (0.85, 70, 260, (0.055, 0.105, 0.09), 1.0)]
    for li, (yy, hmin, hmax, col, al) in enumerate(layers):
        for i in range(30):
            cx = -80 + (W + 160) * i / 29 + rng.uniform(-35, 35)
            base = H - 4 + li * 8
            ht = rng.uniform(hmin, hmax)
            if rng.random() < 0.55:
                conifer(cx, base, ht, col, al)
            else:
                broadleaf(cx, base, ht * 0.9, col, al, spread=rng.uniform(0.8, 1.25))
    # base band / undergrowth
    for i in range(90):
        x = rng.uniform(-20, W + 20); y = H - rng.uniform(0, 60)
        draw_ellipse(cv, x * 2, y * 2, rng.uniform(18, 50) * 2, rng.uniform(10, 24) * 2,
                     np.array((0.05, 0.09, 0.075), np.float32), 1.0)
    rgb, a = cv.finish()
    # vertical fade at the very top for softness
    yy = np.arange(H)[:, None] / H
    a = a * (1.0 - smoothstep(0.28, 0.34, 1 - yy) * 0.0)
    # lighten with haze
    if haze:
        rgb = rgb * (1 - haze) + np.array([0.55, 0.63, 0.68], np.float32) * haze
    save_tex(name + "_col", rgb, alpha=a)

def tex_waterfall(name="waterfall"):
    W, H = 256, 512
    cv = Canvas(W, H, ss=2)
    rng = np.random.default_rng(2101)
    for i in range(46):
        x = rng.uniform(-20, W + 20)
        w = rng.uniform(4, 20)
        for k in range(46):
            t = k / 46
            y = H * (1 - t)
            xx = x + sin(t * 7 + i) * 5
            alpha = 0.35 + 0.4 * (1 - t) + rng.uniform(-0.1, 0.1)
            c = np.array([0.62, 0.78, 0.86], np.float32) * rng.uniform(0.9, 1.08)
            draw_ellipse(cv, xx * 2, y * 2, w * 2, 9, np.clip(c, 0, 1), min(1, alpha))
    # foam at the base
    for i in range(30):
        x = rng.uniform(0, W); y = H - rng.uniform(0, 60)
        draw_ellipse(cv, x * 2, y * 2, rng.uniform(10, 28) * 2, rng.uniform(8, 18) * 2,
                     np.array([0.82, 0.90, 0.93], np.float32), 0.85)
    rgb, a = cv.finish()
    save_tex(name + "_col", rgb, alpha=a)

def build_textures(force=False):
    def need(n):
        return force or not (os.path.exists(os.path.join(TEXDIR, n + "_col.png")) or
                             os.path.exists(os.path.join(TEXDIR, n + "_col.jpg")))
    if need("wood_red"):
        tex_wood("wood_red", hexrgb("#5c1a13"), hexrgb("#a5341f"), 1201, freq=17.0, worn=0.35, rough=0.38, grain=0.35)
    if need("wood_dark"):
        tex_wood("wood_dark", hexrgb("#1d140f"), hexrgb("#54402d"), 1203, freq=20.0, worn=0.2, rough=0.6, grain=0.7)
    if need("wood_pale"):
        tex_wood("wood_pale", hexrgb("#5b4530"), hexrgb("#b3956b"), 1205, freq=16.0, worn=0.4, rough=0.62, grain=0.55)
    if need("stone"):
        tex_stone("stone", hexrgb("#8a8880"), mossy=0.15, seed=1301)
    if need("stone_path"):
        tex_stone("stone_path", hexrgb("#7b786e"), mossy=0.35, seed=1303, rough=0.8)
    if need("stone_moss"):
        tex_stone("stone_moss", hexrgb("#70776a"), mossy=0.9, seed=1305, rough=0.88)
    if need("roof"):
        tex_roof("roof")
    if need("plaster"):
        tex_plaster("plaster")
    if need("gravel"):
        tex_gravel("gravel")
    if need("zen_gravel"):
        try:
            tex_zen_gravel("zen_gravel")
        except NameError:
            pass
    if need("ground"):
        tex_ground("ground")
    if need("moss"):
        tex_moss("moss")
    if need("bark"):
        tex_bark("bark")
    if need("cherry_bark"):
        tex_cherry_bark("cherry_bark")
    if need("cherry"):
        tex_cherry("cherry")
    if need("cherry2"):
        tex_cherry("cherry2", 703)
    if need("cherry3"):
        tex_cherry("cherry3", 705)
    if need("maple"):
        tex_maple("maple")
    if need("maple2"):
        tex_maple("maple2", 713)
    if need("pine"):
        tex_pine("pine")
    if need("bamboo_leaf"):
        tex_bamboo_leaf("bamboo_leaf")
    if need("grass"):
        tex_grass("grass")
    if need("fern"):
        tex_fern("fern")
    if need("petal"):
        tex_petal("petal")
    if need("koi_kohaku"):
        tex_koi("koi_kohaku", "kohaku", 1501)
    if need("koi_showa"):
        tex_koi("koi_showa", "showa", 1503)
    if need("koi_ogon"):
        tex_koi("koi_ogon", "ogon", 1505)
    if need("bamboo"):
        w = h = 256
        v = np.arange(h)[:, None] / h
        u = np.arange(w)[None, :] / w
        n = fbm(w, h, 4, 12, 3, 1601)
        base = mix(np.array([0.18, 0.27, 0.075], np.float32), np.array([0.42, 0.50, 0.16], np.float32),
                   np.clip(0.35 + (n - 0.5) * 0.5 + (1 - v) * 0.15, 0, 1))
        base *= (0.92 + 0.12 * np.sin(u * 2 * pi * 6) ** 2)[..., None]
        save_tex("bamboo_col", base, jpeg=True)
        save_tex("bamboo_nrm", normal_from_height(n, 1.2), normal=True)
    if need("paper"):
        tex_paper("paper")
    if need("plaque"):
        tex_plaque("plaque")
    if need("waterfall"):
        tex_waterfall("waterfall")
    if need("forest"):
        tex_forest("forest", 1901, 0.0)
    if need("forest2"):
        tex_forest("forest2", 1907, 0.22)
    build_core_textures(force)
    log("textures done")

# =============================================================================
#  GROUND COVER / PETALS / DISTANT FOREST
# =============================================================================
PATH_LINES = [
    [(-2.6, -31.0), (-2.2, -27.0), (-2.7, -23.0), (-1.6, -18.4), (-0.6, -13.6), (-0.2, -10.0), (0.0, -8.2)],
    [(-1.7, -18.6), (-5.5, -16.3), (-9.3, -11.8), (-11.4, -6.6), (-12.8, -1.3), (-14.8, 1.3)],
    [(-0.7, -14.4), (1.5, -15.5), (3.2, -16.4), (4.5, -17.1)],
    [(10.4, -21.7), (12.0, -23.3), (12.6, -25.2)],
]
def near_path(x, y, margin=1.1):
    for pl in PATH_LINES:
        for i in range(len(pl) - 1):
            ax, ay = pl[i]; bx, by = pl[i + 1]
            vx, vy = bx - ax, by - ay
            L2 = vx * vx + vy * vy
            t = max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / max(L2, 1e-9)))
            d = hypot(x - (ax + vx * t), y - (ay + vy * t))
            if d < margin:
                return True
    return False

def build_groundcover():
    rng = random.Random(9101)
    log("groundcover")
    grass = []
    tries = 0
    while len(grass) < 2500 and tries < 22000:
        tries += 1
        x = rng.uniform(-40, 40); y = rng.uniform(-38, 30)
        if abs(x) < 6.7 and abs(y) < 6.7:
            continue
        if pond_distance(np.array([x]), np.array([y]))[0] < 0.06:
            continue
        if dist_to_polyline(np.array([x]), np.array([y]), STREAM_PTS)[0] < 2.0:
            continue
        if abs(x - ZEN_C[0]) < 6.2 and abs(y - ZEN_C[1]) < 4.6:
            continue
        if near_path(x, y, 0.7):
            if rng.random() < 0.6:
                continue
        # patchy distribution: avoid an even dotted lawn
        n = float(sample_field(_N2, np.array([x]), np.array([y]))[0])
        if n < 0.36 and rng.random() > 0.35:
            continue
        z = ground_z(x, y)
        s = rng.uniform(0.28, 0.78) * (0.85 + 0.35 * n)
        yaw = rng.uniform(0, 2 * pi)
        grass.append((x, y, z, s, yaw))
    VV = []; FF = []; UU = []; NN = []; off = 0
    for (x, y, z, s, yaw) in grass:
        for k in range(2):
            yy = yaw + k * pi / 2
            ca, sa = cos(yy), sin(yy)
            w = s * 0.85
            def add_quad(px, py, pz, ax, ay, az, bx, by, bz):
                nonlocal off
                VV.append([px - ax, py - ay, pz - az]); VV.append([px + ax, py + ay, pz + az])
                VV.append([px + ax + bx, py + ay + by, pz + az + bz]); VV.append([px - ax + bx, py - ay + by, pz - az + bz])
                FF.append((off, off + 1, off + 2, off + 3))
                UU.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
                NN.append(np.array([[0, 0.25, 1]] * 4, np.float32))
                off += 4
            add_quad(x, y, z, ca * w / 2, sa * w / 2, 0, 0, 0, s * 0.9)
        if rng.random() < 0.5:
            yy = yaw + pi / 4
            ca, sa = cos(yy), sin(yy)
            w = s * 0.6
            VV.append([x - ca * w / 2, y - sa * w / 2, z]); VV.append([x + ca * w / 2, y + sa * w / 2, z])
            VV.append([x + ca * w / 2, y + sa * w / 2, z + s * 0.85]); VV.append([x - ca * w / 2, y - sa * w / 2, z + s * 0.85])
            FF.append((off, off + 1, off + 2, off + 3))
            UU.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
            NN.append(np.array([[0, 0.25, 1]] * 4, np.float32))
            off += 4
    # reeds along the pond margin
    for i in range(170):
        th = rng.uniform(0, 2 * pi)
        wob = pond_wobble(th)
        rr = rng.uniform(0.99, 1.07)
        x = POND_C[0] + cos(th) * POND_RX * wob * rr
        y = POND_C[1] + sin(th) * POND_RY * wob * rr
        z = ground_z(x, y)
        s = rng.uniform(0.45, 0.85)
        yaw = rng.uniform(0, 2 * pi)
        for k in range(2):
            yy = yaw + k * pi / 2
            ca, sa = cos(yy), sin(yy)
            w = s * 0.55
            VV.append([x - ca * w / 2, y - sa * w / 2, z]); VV.append([x + ca * w / 2, y + sa * w / 2, z])
            VV.append([x + ca * w / 2, y + sa * w / 2, z + s]); VV.append([x - ca * w / 2, y - sa * w / 2, z + s])
            FF.append((off, off + 1, off + 2, off + 3))
            UU.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
            NN.append(np.array([[0, 0.3, 1]] * 4, np.float32))
            off += 4
    emit("Groundcover", "M_grass", np.array(VV, np.float32), FF, np.concatenate(UU, 0),
         matrix=False, N=np.concatenate(NN, 0))
    log("  grass clumps", len(grass))
    # ferns near rocks / trees / shore
    fern_anchors = []
    for i in range(340):
        x = rng.uniform(-38, 38); y = rng.uniform(-36, 28)
        if pond_distance(np.array([x]), np.array([y]))[0] < 0.05 or abs(x) < 6.8 and abs(y) < 6.8:
            continue
        near = False
        for (a, b) in [(-11, 8), (-15, -11), (26.5, -19), (-24, -22), (11.5, 10), (-27, 10), (29, 2), (-17.5, -16)]:
            if hypot(x - a, y - b) < 5.5:
                near = True
                break
        if not near and rng.random() < 0.7:
            continue
        z = ground_z(x, y)
        s = rng.uniform(0.45, 0.85)
        fern_anchors.append(((x, y, z + s * 0.45), s))
    emit_cards("Groundcover", "M_fern", fern_anchors, rng, upright=2, horizontal=0, tall=0.95,
               center=(0, -5, -1), up=1.0)
    # fallen petals around cherries
    petal_quads = []
    for (cx, cy, cs, cseed, lean) in [(-11.0, 8.2, 1.1, 101, 0), (-15.5, -11.0, 0.92, 102, 0),
                                      (11.5, 10.0, 0.92, 103, 0), (26.5, -19.0, 1.0, 104, 0),
                                      (-24.0, -22.0, 0.95, 105, 0), (3.0, -25.5, 0.8, 106, 0)]:
        for k in range(360):
            a = rng.uniform(0, 2 * pi); r = sqrt(rng.uniform(0, 1)) * 5.5 * cs
            x = cx + cos(a) * r; y = cy + sin(a) * r
            if pond_distance(np.array([x]), np.array([y]))[0] < 0.03:
                continue
            if dist_to_polyline(np.array([x]), np.array([y]), STREAM_PTS)[0] < 1.6:
                continue
            z = ground_z(x, y) + 0.018
            s = rng.uniform(0.07, 0.13)
            yaw = rng.uniform(0, 2 * pi)
            petal_quads.append((x, y, z, s, yaw))
    VV = []; FF = []; UU = []; NN = []; off = 0
    rngp = random.Random(55)
    for (x, y, z, s, yaw) in petal_quads:
        ca, sa = cos(yaw), sin(yaw)
        ax = np.array([ca, sa, 0], np.float32) * (s / 2)
        ay = np.array([-sa, ca, 0], np.float32) * (s / 2)
        c = np.array([x, y, z], np.float32)
        VV.extend([c - ax - ay, c + ax - ay, c + ax + ay, c - ax + ay])
        FF.append((off, off + 1, off + 2, off + 3))
        UU.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
        NN.append(np.array([[0, 0, 1]] * 4, np.float32))
        off += 4
    emit("Groundcover", "M_petal", np.array(VV, np.float32), FF, np.concatenate(UU, 0),
         matrix=False, N=np.concatenate(NN, 0))
    log("  petals", len(petal_quads))

def forest_height(x, y):
    r = hypot(x, y)
    if r < 76:
        return ground_z(x, y)
    n = sample_field(_N1, np.array([x]), np.array([y]))[0]
    return 1.5 + (r - 70) * 0.06 + n * 7.0

def build_distant_forest():
    # The horizon is handled by layered mountain ridges; no billboard forest band.
    log("distant ridges only")

def curved_beam_x(group, mat, x0, x1, zf, y0, depth, height, n=14, M=None, dark_top=False):
    V = []; F = []
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        z = zf(x)
        V.extend([[x, y0 - depth / 2, z - height / 2], [x, y0 + depth / 2, z - height / 2],
                  [x, y0 + depth / 2, z + height / 2], [x, y0 - depth / 2, z + height / 2]])
    for i in range(n):
        a = i * 4; b = (i + 1) * 4
        F += [(a, a + 1, b + 1, b), (a + 3, b + 3, b + 2, a + 2),
              (a + 1, a + 2, b + 2, b + 1), (a, b, b + 3, a + 3)]
    F.append((0, 3, 2, 1))
    e = n * 4
    F.append((e, e + 1, e + 2, e + 3))
    V = np.array(V, np.float32)
    emit(group, mat, V, F, uv_box(V, F, off=(R.random() * 4, 0)), M)

def build_torii():
    log("torii")
    g = "Torii"
    cx, cy = TORII
    gz = ground_z(cx, cy)
    yaw = -0.10
    Mt = mat4((cx, cy, gz), (0, 0, yaw))
    def P(x, y, z):
        return tuple(xf(np.array([[x, y, z]], np.float32), Mt)[0])
    # pillars
    for sx in (-1, 1):
        base = (sx * 3.05, 0, -0.05)
        top = (sx * 2.92, 0, 6.05)
        pts = np.array([P(*base), P(sx * 3.00, 0, 3.0), P(*top)], np.float32)
        V, F, UV = p_tube(pts, np.array([0.31, 0.285, 0.25], np.float32), 14, True, 0.8)
        emit(g, "M_wood_red", V, F, UV)
        # black foot band
        emit_cyl(g, "M_iron", 0.345, 0.33, 0.55, loc=P(sx * 3.05, 0, 0.10), rot=(0, 0, yaw), segs=14)
        # stone footing
        emit_box(g, "M_stone", (1.15, 1.15, 0.42), P(sx * 3.05, 0, -0.18), (0, 0, yaw), 0.03)
    # nuki beam
    V, F = p_box((8.25, 0.30, 0.36))
    emit(g, "M_wood_red", V, F, uv_box(V, F, off=(0, 0)), Mt @ np.array(Matrix.Translation((0, 0, 4.62)), np.float32))
    for sx in (-1, 1):
        # wedge blocking
        emit_box(g, "M_wood_dark", (0.24, 0.40, 0.56), P(sx * 3.05, 0, 4.62), (0, 0, yaw), 0.01)
    # shimaki
    curved_beam_x(g, "M_wood_red", -4.0, 4.0, lambda x: 5.92 + 0.10 * (abs(x) / 4.0) ** 2.2,
                  0, 0.38, 0.26, 16, Mt)
    # kasagi (main curved lintel)
    curved_beam_x(g, "M_wood_red", -4.55, 4.55, lambda x: 6.33 + 0.33 * (abs(x) / 4.55) ** 2.4,
                  0, 0.50, 0.40, 18, Mt)
    curved_beam_x(g, "M_wood_dark", -4.55, 4.55, lambda x: 6.54 + 0.33 * (abs(x) / 4.55) ** 2.4,
                  0, 0.54, 0.07, 18, Mt)
    # gakuzuka + plaque
    emit_box(g, "M_wood_red", (0.60, 0.28, 1.05), P(0, 0, 5.26), (0, 0, yaw), 0.01)
    emit_box(g, "M_plaque", (0.74, 0.06, 1.10), P(0, -0.17, 5.30), (0, 0, yaw), 0.008)
    # shimenawa rope with sag
    rr = []
    for i in range(15):
        t = i / 14
        x = -2.65 + 5.3 * t
        z = 4.88 - 0.28 * sin(pi * t)
        rr.append(P(x, -0.34, z))
    Vr, Fr, UVr = p_tube(np.array(rr, np.float32), np.full(15, 0.065, np.float32), 8, True, 1.0)
    emit(g, "M_rope", Vr, Fr, UVr)
    # shide paper streamers
    for k in range(4):
        x = -1.95 + k * 1.30
        z0 = 4.76 - 0.28 * sin(pi * (x + 2.65) / 5.3)
        for q in range(4):
            w = 0.14
            dz = 0.16
            yoff = -0.36 + (0.035 if q % 2 == 0 else -0.035)
            zc = z0 - q * dz
            Vq, Fq = p_box((w, 0.012, dz))
            emit(g, "M_streamer", Vq, Fq, uv_unit(Vq, Fq), Mt @ np.array(Matrix.Translation((x, yoff, zc)), np.float32))
    log("torii done")

def build_bridge():
    log("bridge")
    g = "Bridge"
    cx, cy = 7.60, -19.60
    ang = atan2(-0.606, 0.795)
    half = 3.6
    axis = np.array([cos(ang), sin(ang), 0], np.float32)
    across = np.array([-sin(ang), cos(ang), 0], np.float32)
    zW = ground_z(cx - axis[0] * half, cy - axis[1] * half) + 0.10
    zE = ground_z(cx + axis[0] * half, cy + axis[1] * half) + 0.10
    z_end = (zW + zE) / 2
    rise = 1.28
    def arc(x):
        t = np.clip(abs(x) / half, 0, 1)
        return z_end + rise * (np.cos(t * pi / 2) ** 1.35)
    w = 2.45
    for i in range(26):
        x = -half + (i + 0.5) * (2 * half / 26)
        z = arc(x)
        slope = (arc(x + 0.02) - arc(x - 0.02)) / 0.04
        pitch = -atan(slope)
        wp = np.array([cx, cy, 0], np.float32) + axis * x
        emit_box(g, "M_wood_pale", (2 * half / 26 - 0.025, w, 0.10), (wp[0], wp[1], z),
                 (0, pitch, ang), 0.01)
    # side stringers following the arc
    for side in (-1, 1):
        pts = []
        for k in range(15):
            x = -half + 2 * half * k / 14
            p = np.array([cx, cy, arc(x) - 0.16], np.float32) + axis * x + across * (side * w / 2)
            pts.append(p)
        Vb, Fb, UVb = p_tube(np.array(pts, np.float32), np.full(15, 0.095, np.float32), 6, True, 1.0)
        emit(g, "M_wood_dark", Vb, Fb, UVb)
    # cross beams under deck
    for k in range(7):
        x = -half + 0.4 + k * 1.0
        p = np.array([cx, cy, arc(x) - 0.28], np.float32) + axis * x
        emit_box(g, "M_wood_dark", (0.14, w + 0.3, 0.16), (p[0], p[1], p[2]), (0, 0, ang), 0.01)
    # railings
    for side in (-1, 1):
        yoff = side * (w / 2 - 0.12)
        posts = []
        for k in range(9):
            x = -half + 0.18 + (2 * half - 0.36) * k / 8
            z = arc(x)
            p = np.array([cx, cy, z + 0.45], np.float32) + axis * x + across * yoff
            emit_box(g, "M_wood_red", (0.12, 0.12, 0.90), (p[0], p[1], p[2]), (0, 0, ang), 0.008)
            pv, pf, puv = p_uvsphere(0.055, 10, 6)
            emit(g, "M_gold", pv, pf, puv, mat4((p[0], p[1], z + 0.92), (0, 0, 0)))
            posts.append(np.array([p[0], p[1], z + 0.92], np.float32))
            # lower balusters
            if k < 8:
                xm = x + (2 * half - 0.36) / 16
                pm = np.array([cx, cy, arc(xm) + 0.30], np.float32) + axis * xm + across * yoff
                emit_box(g, "M_wood_red", (0.035, 0.035, 0.55), (pm[0], pm[1], pm[2]), (0, 0, ang), 0.002)
        # top rail and lower rail
        Vt, Ft, UVt = p_tube(np.array(posts, np.float32), np.full(len(posts), 0.055, np.float32), 7, True, 1.0)
        emit(g, "M_wood_red", Vt, Ft, UVt)
        low = np.array(posts, np.float32).copy()
        low[:, 2] -= 0.55
        Vl, Fl, UVl = p_tube(low, np.full(len(low), 0.04, np.float32), 6, True, 1.0)
        emit(g, "M_wood_red", Vl, Fl, UVl)
    # stone abutments
    for sx in (-1, 1):
        p = np.array([cx, cy, z_end - 0.55], np.float32) + axis * (sx * (half + 0.35))
        emit_box(g, "M_stone", (1.6, 3.6, 1.0), (p[0], p[1], p[2]), (0, 0, ang), 0.03)
    log("bridge done")

def hex_faces(n=6):
    return [i * 2 * pi / n for i in range(n)]

def add_lantern(x, y, rot=0.0, S=1.0):
    g = "Lanterns"
    z0 = ground_z(x, y)
    M = mat4((x, y, z0), (0, 0, rot))
    def em(mat, V, F, UV, z=0.0, rz=0.0):
        emit(g, mat, V, F, UV, M @ np.array(Matrix.Translation((0, 0, z)), np.float32))
    # base
    V, F, UV = p_cyl(0.44 * S, 0.40 * S, 0.18 * S, 6, True, 0.7)
    em("M_stone_moss", V, F, UV, 0.02)
    V, F, UV = p_cyl(0.33 * S, 0.30 * S, 0.20 * S, 6, True, 0.8)
    em("M_stone", V, F, UV, 0.20)
    # shaft
    V, F, UV = p_cyl(0.18 * S, 0.145 * S, 0.86 * S, 6, True, 0.8)
    em("M_stone", V, F, UV, 0.38)
    V, F, UV = p_cyl(0.25 * S, 0.25 * S, 0.10 * S, 6, True, 0.8)
    em("M_stone", V, F, UV, 0.50)
    # chudai platform with lotus petals
    V, F, UV = p_cyl(0.42 * S, 0.46 * S, 0.16 * S, 6, True, 0.8)
    em("M_stone", V, F, UV, 1.24 * S)
    for a in hex_faces(6):
        Vp, Fp, UVp = p_lathe([(0.0, 0.0), (0.10, 0.03), (0.09, 0.10), (0.0, 0.15)], 6)
        emit(g, "M_stone", Vp, Fp, UVp, M @ np.array(Matrix.Translation((cos(a) * 0.40 * S, sin(a) * 0.40 * S, 1.27 * S)), np.float32))
    # fire box
    # fire box corner pillars at hex vertices
    for a in hex_faces(6):
        px = cos(a) * 0.29 * S; py = sin(a) * 0.29 * S
        Vp, Fp = p_box((0.07 * S, 0.07 * S, 0.46 * S), 0.008)
        emit(g, "M_stone", Vp, Fp, uv_box(Vp, Fp, off=(0, 0)),
             M @ np.array(Matrix.Translation((px, py, 1.70 * S)), np.float32))
    for zz, rr in ((1.44, 0.34), (1.94, 0.34)):
        Vp, Fp, UVp = p_cyl(rr * S, rr * S, 0.075 * S, 6, True, 0.9)
        em("M_stone", Vp, Fp, UVp, zz * S)
    # glow core
    Vg, Fg, UVg = p_cyl(0.205 * S, 0.205 * S, 0.40 * S, 6, True, 1.0)
    em("M_glow", Vg, Fg, UVg, 1.46 * S)
    # roof
    Vr, Fr, UVr = p_lathe([(0.62, 0.0), (0.58, 0.055), (0.45, 0.15), (0.30, 0.25), (0.12, 0.32), (0.0, 0.35)], 6, 0.9)
    em("M_stone", Vr, Fr, UVr, 1.94 * S)
    # upturned corner tips
    for a in hex_faces(6):
        px = cos(a) * 0.55 * S; py = sin(a) * 0.55 * S
        Vh, Fh, UVh = p_tube(np.array([[px * 0.9, py * 0.9, 1.96 * S],
                                       [px * 1.06, py * 1.06, 1.99 * S],
                                       [px * 1.14, py * 1.14, 2.08 * S]], np.float32),
                             np.array([0.055 * S, 0.045 * S, 0.012 * S], np.float32), 6, True, 1.0)
        emit(g, "M_stone", Vh, Fh, UVh, M)
    # finial
    pv, pf, puv = p_uvsphere(0.10 * S, 12, 8)
    em("M_stone", pv, pf, puv, 2.34 * S)
    emit_cyl(g, "M_stone", 0.05 * S, 0.005 * S, 0.16 * S, loc=(x, y, z0 + 2.40 * S), rot=(0, 0, rot), segs=8)
    # moss at base
    add_moss_disc(x, y, 0.55 * S, int(x * 31 + y * 7))
    # viewer light marker
    o = bpy.data.objects.new("LanternLight_%d_%d" % (int(x * 10), int(y * 10)), None)
    bpy.data.collections["Garden"].objects.link(o)
    o.location = (x, y, z0 + 1.70 * S)
    o.empty_display_size = 0.2

def build_lanterns():
    spots = [(-6.4, -29.8, 0.2, 1.0), (1.2, -29.8, -0.2, 1.0), (-4.0, -9.4, 0.0, 0.9),
             (4.0, -9.4, 0.0, 0.9), (-9.8, 3.8, 0.4, 1.0), (6.8, -15.4, -0.5, 0.95),
             (11.8, -9.8, 0.1, 0.95), (10.0, -17.2, -0.2, 0.7)]
    for (x, y, r, s) in spots:
        add_lantern(x, y, r, s)
    log("lanterns done")

def build_fences():
    log("fences")
    g = "Fence"
    # bamboo screen behind zen garden
    y0 = 10.75
    x0, x1 = -23.5, -11.0
    zs = []
    for i in range(120):
        x = x0 + (x1 - x0) * i / 119
        z = ground_z(x, y0)
        h = 1.70 + 0.05 * sin(i * 0.7)
        V, F, UV = p_cyl(0.036, 0.032, h, 6, True, 1.0)
        emit(g, "M_bamboo_stalk", V, F, UV, mat4((x, y0 + R.uniform(-0.02, 0.02), z), (0.01, 0.01, 0)))
    for zz in (0.35, 0.95, 1.55):
        pts = np.array([[x, y0, ground_z(x, y0) + zz] for x in np.linspace(x0, x1, 8)], np.float32)
        V, F, UV = p_tube(pts, np.full(len(pts), 0.045, np.float32), 7, True, 1.0)
        emit(g, "M_bamboo_stalk", V, F, UV)
    # posts
    for x in (x0, -17.2, x1):
        z = ground_z(x, y0)
        emit_cyl(g, "M_wood_dark", 0.09, 0.08, 1.95, loc=(x, y0, z), segs=8)
    # rustic fence along west and south boundary
    def fence_line(pts, step=2.7):
        for i in range(len(pts) - 1):
            ax, ay = pts[i]; bx, by = pts[i + 1]
            L = hypot(bx - ax, by - ay)
            n = max(1, int(L / step))
            for k in range(n + 1):
                t = k / n
                x = ax + (bx - ax) * t; y = ay + (by - ay) * t
                z = ground_z(x, y)
                ang = atan2(by - ay, bx - ax)
                emit_cyl(g, "M_wood_pale", 0.085, 0.075, 1.25, loc=(x, y, z), rot=(0, 0, ang), segs=8)
                emit_box(g, "M_wood_dark", (0.20, 0.20, 0.10), (x, y, z + 1.25), (0, 0, ang), 0.01)
            for k in range(n):
                t0 = k / n; t1 = (k + 1) / n
                xa = ax + (bx - ax) * t0; ya = ay + (by - ay) * t0
                xb = ax + (bx - ax) * t1; yb = ay + (by - ay) * t1
                za = ground_z(xa, ya); zb = ground_z(xb, yb)
                for zz in (0.35, 0.75, 1.12):
                    beam_m(g, "M_wood_pale", (xa, ya, za + zz), (xb, yb, zb + zz), 0.06, 0.10)
    fence_line([(-33.0, -36.0), (-33.0, 24.0)], 2.9)
    fence_line([(-33.0, -37.0), (-8.0, -37.0)], 3.0)
    fence_line([(4.0, -37.0), (33.0, -37.0)], 3.0)
    log("fences done")

def build_details():
    log("details")
    g = "Details"
    # tsukubai basin
    x, y = -13.2, 2.4
    z = ground_z(x, y)
    V, F, UV = p_cyl(0.48, 0.44, 0.38, 16, True, 0.8)
    emit(g, "M_stone_moss", V, F, UV, mat4((x, y, z - 0.05), (0, 0, 0)))
    V, F, UV = p_cyl(0.36, 0.33, 0.05, 16, True, 1.0)
    emit(g, "M_water", V, F, UV, mat4((x, y, z + 0.28), (0, 0, 0)))
    # bamboo spout
    pts = np.array([[x - 0.75, y, z + 0.55], [x - 0.55, y, z + 0.65], [x - 0.22, y, z + 0.57]], np.float32)
    V, F, UV = p_tube(pts, np.array([0.045, 0.05, 0.045], np.float32), 7, True, 1.0)
    emit(g, "M_bamboo_stalk", V, F, UV)
    V, F, UV = p_cyl(0.06, 0.06, 0.7, 8, True, 1.0)
    emit(g, "M_bamboo_stalk", V, F, UV, mat4((x - 0.8, y, z), (0, 0, 0)))
    # ladle
    V, F, UV = p_cyl(0.10, 0.10, 0.06, 12, True, 1.0)
    emit(g, "M_bamboo_stalk", V, F, UV, mat4((x + 0.02, y + 0.35, z + 0.34), (0, 0, 0)))
    beam_m(g, "M_bamboo_stalk", (x + 0.05, y + 0.36, z + 0.36), (x + 0.05, y + 0.72, z + 0.40), 0.025, 0.025)
    # bench by the pond
    bx, by = 13.5, -24.0
    bz = ground_z(bx, by)
    byaw = radians(35)
    for i in range(3):
        emit_box(g, "M_wood_pale", (2.2, 0.16, 0.06), (bx, by, bz + 0.46 + i * 0.02),
                 (0, 0, byaw), 0.01)
    for sx in (-1, 1):
        for sy in (-1, 1):
            px = bx + cos(byaw) * sx * 0.9 - sin(byaw) * sy * 0.22
            py = by + sin(byaw) * sx * 0.9 + cos(byaw) * sy * 0.22
            emit_cyl(g, "M_wood_dark", 0.055, 0.05, 0.48, loc=(px, py, bz), segs=8)
    # island moss carpet
    add_moss_disc(8.6, -18.3, 2.1, 991)
    # stepping stones across the pond shelf
    for (sx, sy) in [(5.2, -17.8), (6.4, -18.5), (7.6, -19.1), (8.8, -19.7)]:
        V, F = p_slab(0.38, int(sx * 19 + sy * 11), 8, 0.10)
        emit(g, "M_stone_path", V, F, uv_box(V, F, off=(R.random() * 4, 0)),
             mat4((sx, sy, ground_z(sx, sy) - 0.05), (0, 0, R.uniform(0, 6))))
    # stepping stones at tsukubai
    for (sx, sy) in [(-12.2, 1.4), (-11.4, 0.7), (-10.8, -0.2)]:
        V, F = p_slab(0.42, int(sx * 17 + sy * 9), 8, 0.10)
        emit(g, "M_stone_path", V, F, uv_box(V, F, off=(R.random() * 5, 0)),
             mat4((sx, sy, ground_z(sx, sy) - 0.06), (0, 0, R.uniform(0, 6))))
    # wind chime near the pagoda veranda
    # (small bronze bell hanging from the eave)
    x, y, z = 2.5, -4.2, 4.35
    emit_cyl(g, "M_bronze", 0.008, 0.008, 0.35, loc=(x, y, z), segs=6)
    V, F, UV = p_lathe([(0.0, 0.0), (0.10, 0.12), (0.13, 0.26), (0.10, 0.34), (0.03, 0.36)], 12)
    emit(g, "M_bronze", V, F, UV, mat4((x, y, z - 0.5), (0, 0, 0)))
    log("details done")

def build_lily_and_koi():
    log("lily and koi")
    rng = random.Random(9501)
    g = "PondLife"
    cx, cy = POND_C
    for i in range(26):
        th = rng.uniform(0, 2 * pi)
        wob = pond_wobble(th)
        rr = rng.uniform(0.55, 0.92)
        x = cx + cos(th) * POND_RX * wob * rr
        y = cy + sin(th) * POND_RY * wob * rr
        r = rng.uniform(0.16, 0.42)
        n = 20
        V = []; F = []
        z = WATER_Z + 0.012
        V.append([x, y, z])
        a0 = rng.uniform(0, 2 * pi)
        for k in range(n):
            a = a0 + 0.35 + (2 * pi - 0.45) * k / (n - 1)
            rr2 = r * (1 + 0.05 * sin(k * 1.7))
            V.append([x + cos(a) * rr2, y + sin(a) * rr2, z + 0.012 + 0.02 * sin(k / n * pi)])
        for k in range(n - 1):
            F.append((0, k + 1, k + 2))
        emit(g, "M_lily", np.array(V, np.float32), F, uv_unit(np.array(V, np.float32), F), matrix=False)
        # occasional lotus flower
        if i % 6 == 0:
            fx, fy = x, y
            for k in range(8):
                a = k * 2 * pi / 8
                Vp, Fp, UVp = p_uvsphere(1.0, 8, 6)
                Vp[:, 0] *= 0.055; Vp[:, 1] *= 0.025; Vp[:, 2] *= 0.13
                Vp[:, 2] += 0.09
                emit(g, "M_lotus", Vp, Fp, UVp,
                     mat4((fx + cos(a) * 0.06, fy + sin(a) * 0.06, z + 0.02), (0.55, 0, a)))
            pg = p_uvsphere(0.035, 8, 6)
            emit(g, "M_gold", pg[0], pg[1], pg[2], mat4((fx, fy, z + 0.11), (0, 0, 0)))
    # koi are separate animated objects
    for i in range(6):
        side = 1 if i % 2 == 0 else -1
        x = cx + rng.uniform(-4.0, 4.0); y = cy + rng.uniform(-3.0, 3.0)
        build_koi_object(i, x, y, WATER_Z - 0.45 - rng.uniform(0, 0.35), rng.uniform(0, 2 * pi))
    log("pond life done")

def build_koi_object(idx, x, y, z, yaw):
    length = R.uniform(0.52, 0.72)
    rings = 16; segs = 12
    V = []; F = []; UV = []; mats = []
    # rings along +X (nose at +X)
    for i in range(rings + 1):
        t = i / rings
        px = (t - 0.42) * length
        # body profile: rounded head, max girth around t=0.62, taper to tail
        prof = (sin(pi * min(1, t * 1.02)) ** 0.52) * (1 - 0.30 * t)
        ry = 0.105 * length * (prof + 0.06) * 1.7
        rz = 0.125 * length * (prof + 0.06) * 1.7
        for j in range(segs + 1):
            a = j / segs * 2 * pi
            V.append([px, cos(a) * ry, sin(a) * rz + 0.02 * length])
    for i in range(rings):
        for j in range(segs):
            a = i * (segs + 1) + j; b = a + 1; c = a + segs + 2; d = a + segs + 1
            F.append((a, b, c, d)); mats.append(0)
            UV.append(np.array([[i / rings, j / segs], [i / rings, (j + 1) / segs],
                                [(i + 1) / rings, (j + 1) / segs], [(i + 1) / rings, j / segs]], np.float32))
    # caps
    ci = len(V); V.append([(0 - 0.42) * length, 0, 0.02 * length]); ci2 = len(V); V.append([(1 - 0.42) * length, 0, 0.02 * length])
    for j in range(segs):
        a = j; b = j + 1
        F.append((ci, b, a)); mats.append(0)
        UV.append(np.array([[0, 0], [0.1, j / segs], [0.1, (j + 1) / segs]], np.float32))
        aa = rings * (segs + 1) + j; bb = aa + 1
        F.append((ci2, aa, bb)); mats.append(0)
        UV.append(np.array([[1, 0], [0.9, j / segs], [0.9, (j + 1) / segs]], np.float32))
    def fin(vs, uvs):
        base = len(V)
        V.extend(vs)
        nn = len(vs)
        if nn == 4:
            F.append((base, base + 1, base + 2, base + 3)); mats.append(1)
        else:
            F.append((base, base + 1, base + 2)); mats.append(1)
        UV.append(np.array(uvs, np.float32))
    # tail fin (two lobes)
    tx = (-0.42 - 0.22) * length
    tz = 0.02 * length
    fin([[(-0.42) * length, 0, tz], [tx, 0, tz + 0.19 * length], [tx, 0, tz], [tx, 0, tz - 0.19 * length]],
        [[0.2, 0.5], [0, 1], [0, 0.5], [0, 0]])
    # dorsal fin
    fin([[-0.12 * length, 0, 0.13 * length], [0.14 * length, 0, 0.15 * length], [0.10 * length, 0, 0.23 * length],
         [-0.10 * length, 0, 0.20 * length]], [[0.3, 0.5], [0.7, 0.5], [0.6, 1], [0.35, 1]])
    # pectoral fins
    for s in (-1, 1):
        fin([[0.22 * length, s * 0.06 * length, 0], [0.10 * length, s * 0.22 * length, -0.04 * length],
             [0.06 * length, s * 0.10 * length, 0.02 * length]], [[0.5, 0.5], [0.2, 0.4], [0.4, 0.2]])
    V = np.array(V, np.float32)
    F = [tuple(f) for f in F]
    mesh = bpy.data.meshes.new(f"Koi_{chr(65 + idx)}")
    mesh.from_pydata(V.tolist(), [], F)
    mesh.validate()
    mesh.update()
    obj = bpy.data.objects.new(f"Koi_{chr(65 + idx)}", mesh)
    bpy.data.collections["Garden"].objects.link(obj)
    mats_names = ["M_koi_ogon", "M_koi_kohaku", "M_koi_showa"]
    body_mat = mats_names[idx % 3]
    obj.data.materials.append(MATS[body_mat])
    obj.data.materials.append(MATS["M_koi_fin"])
    for p, mi in zip(mesh.polygons, mats):
        p.material_index = mi
        p.use_smooth = True
    uvl = mesh.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.concatenate(UV, 0).ravel())
    obj.location = (x, y, z)
    obj.rotation_euler = (0, 0, yaw)
    obj.scale = (1.25, 1.25, 1.25)
    obj["koi_body"] = body_mat
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    try:
        bpy.ops.object.shade_smooth()
    except Exception:
        pass

def add_waterfall_foam():
    g = "Water"
    rng = random.Random(9701)
    for i in range(26):
        x = 26.45 + rng.uniform(-1.1, 1.1)
        y = -5.25 + rng.uniform(-0.8, 0.8)
        z = WATER_Z + rng.uniform(0.0, 0.22)
        r = rng.uniform(0.12, 0.38)
        V, F, UV = p_uvsphere(r, 12, 8)
        V[:, 2] *= 0.35
        emit(g, "M_foam", V, F, UV, mat4((x, y, z), (0, 0, rng.uniform(0, 6))))
    # small foam along the stream
    for i in range(14):
        t = rng.uniform(0.1, 0.8)
        p = STREAM_PTS[int(t * (len(STREAM_PTS) - 1))]
        x = p[0] + rng.uniform(-0.6, 0.6); y = p[1] + rng.uniform(-0.6, 0.6)
        z = stream_water_z(t * 12) + 0.01
        V, F, UV = p_uvsphere(rng.uniform(0.08, 0.2), 10, 6)
        V[:, 2] *= 0.3
        emit(g, "M_foam", V, F, UV, mat4((x, y, z), (0, 0, 0)))

# =============================================================================
#  BUILD / EXPORT / RENDER
# =============================================================================
def build_all():
    reset_scene()
    build_textures()
    build_materials()
    build_terrain()
    build_water()
    build_rocks()
    build_paths()
    build_zen_garden()
    build_moss_patches()
    build_pagoda()
    build_vegetation()
    build_shrubs()
    build_groundcover()
    build_distant_forest()
    build_torii()
    build_bridge()
    build_lanterns()
    build_fences()
    build_details()
    build_lily_and_koi()
    add_waterfall_foam()
    finalize_all()
    log("all geometry built")

def export_glb(path):
    coll = bpy.data.collections["Garden"]
    bpy.ops.object.select_all(action="DESELECT")
    n = 0
    for o in coll.all_objects:
        if o.type in ("EMPTY", "MESH", "CURVE", "SURFACE"):
            o.select_set(True)
            n += 1
    bpy.context.view_layer.objects.active = next((o for o in coll.all_objects if o.type == "MESH"), None)
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True,
        export_apply=True, export_yup=True, export_materials="EXPORT",
        export_texcoords=True, export_normals=True, export_tangents=False,
        export_attributes=False, export_cameras=False, export_lights=False,
        export_animations=False, export_extras=True, export_image_format="AUTO",
        export_keep_originals=False, export_def_bones=False, export_skins=False,
        export_morph=False, export_all_influences=False, export_try_sparse_sk=False,
    )
    log("exported", path, "objects:", n, os.path.getsize(path) / 1e6, "MB")

def setup_cameras():
    cam_hero = make_camera("Cam_Hero", (-4.0, -66.0, 8.5), (2.0, -6.0, 10.0), lens=30)
    cam_walk = make_camera("Cam_Walk", (-3.4, -36.0, 2.4), (1.0, -2.0, 6.5), lens=30)
    cam_pond = make_camera("Cam_Pond", (4.0, -22.5, 3.0), (22.0, -9.0, 2.0), lens=34)
    cam_air = make_camera("Cam_Aerial", (-34.0, -42.0, 34.0), (2.0, -4.0, 3.0), lens=36)
    cam_detail = make_camera("Cam_Detail", (8.0, -25.0, 4.0), (2.0, -12.0, 2.0), lens=45)
    return dict(hero=cam_hero, walk=cam_walk, pond=cam_pond, aerial=cam_air, detail=cam_detail)

def main():
    build_all()
    setup_render(samples=int(os.environ.get("SAMPLES", "140")), res=(1920, 1080))
    world_sky()
    make_sun()
    cams = setup_cameras()
    scene = bpy.context.scene
    scene.camera = cams["hero"]
    setup_render(samples=int(os.environ.get("SAMPLES", "140")), res=(1920, 1080))
    # pack textures so the .blend is self contained
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        log("pack failed", e)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "garden.blend"))
    log("saved garden.blend")
    export_glb(os.path.join(ROOT, "garden.glb"))
    render_list = os.environ.get("RENDER", "hero").split(",")
    for name in render_list:
        cam = cams.get(name.strip())
        if cam is None:
            continue
        scene.camera = cam
        path = os.path.join(ROOT, "previews", f"{name}.png")
        render_view(cam, path)
    # final deliverable preview
    scene.camera = cams["hero"]
    scene.render.filepath = os.path.join(ROOT, "preview.png")
    bpy.ops.render.render(write_still=True)
    log("FINAL DONE")

if __name__ == "__main__":
    main()
