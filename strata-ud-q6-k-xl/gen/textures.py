"""Procedural PBR texture generation with numpy.

Every generator returns a dict of layers:
    {'base': (h,w,3) display-space 0..1,
     'alpha': optional (h,w) 0..1,
     'rough': optional (h,w) 0..1,
     'metal': optional (h,w) 0..1,
     'ao': optional (h,w) 0..1,
     'height': optional (h,w) 0..1,   -> converted to a tangent normal map
     'normal': optional already-built normal map bytes}

`save_layer_set()` writes JPEG base colour (or PNG when alpha is present) plus
PNG normal / roughness maps, and returns the file paths.
"""
import os
import math
import numpy as np

from . import noise as N

TEXDIR = None  # set by materials.init()

W = H = 512


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------

def write_png_rgb(path, arr):
    import bpy
    h, w = arr.shape[:2]
    ch = 3 if arr.ndim == 2 or arr.shape[2] == 3 else 4
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
        ch = 3
    flat = np.ones((h, w, 4), dtype=np.float32)
    flat[:, :, :ch] = a[:, :, :ch] if ch == 4 else a
    img = bpy.data.images.new(os.path.basename(path).rsplit('.', 1)[0], w, h,
                              alpha=(ch == 4), float_buffer=False)
    img.colorspace_settings.name = 'sRGB' if not path.endswith(('_n.png', '_r.png', '_orm.png')) else 'Non-Color'
    img.pixels.foreach_set(flat.ravel())
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    img.pack()
    bpy.data.images.remove(img)
    return path


def write_jpeg_rgb(path, arr, quality=90):
    import bpy
    h, w = arr.shape[:2]
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    flat = np.ones((h, w, 4), dtype=np.float32)
    flat[:, :, :3] = a[:, :, :3]
    img = bpy.data.images.new(os.path.basename(path).rsplit('.', 1)[0], w, h,
                              alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'sRGB'
    img.pixels.foreach_set(flat.ravel())
    img.filepath_raw = path
    img.file_format = 'JPEG'
    try:
        img.file_format = 'JPEG'
        img.save()
    except Exception:
        img.file_format = 'PNG'
        img.save()
    img.pack()
    bpy.data.images.remove(img)
    return path


def downsample_area(arr, nw, nh):
    """Integer-ish area downsample (no external deps)."""
    a = np.asarray(arr, dtype=np.float32)
    h, w = a.shape[:2]
    fy = max(1, int(round(h / float(nh))))
    fx = max(1, int(round(w / float(nw))))
    hh, ww = h - (h % fy), w - (w % fx)
    b = a[:hh, :ww]
    if b.ndim == 2:
        b = b.reshape(hh // fy, fy, ww // fx, fx)
        return b.mean(axis=(1, 3))
    b = b.reshape(hh // fy, fy, ww // fx, fx, a.shape[2])
    return b.mean(axis=(1, 3))


def save_layer_set(name, layer, outdir, base_fmt='jpg', normal=True,
                   rough=True, ao_in_rough=True, quality=90):
    """Write a layer dict to disk. Returns dict of written paths."""
    os.makedirs(outdir, exist_ok=True)
    out = {}
    base = layer['base']
    if 'alpha' in layer:
        h, w = base.shape[:2]
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = np.clip(base, 0, 1)
        rgba[:, :, 3] = np.clip(layer['alpha'], 0, 1)
        out['base'] = write_png_rgb(os.path.join(outdir, name + "_b.png"), rgba)
    elif base_fmt == 'jpg':
        out['base'] = write_jpeg_rgb(os.path.join(outdir, name + "_b.jpg"),
                                     np.clip(base, 0, 1), quality)
    else:
        out['base'] = write_png_rgb(os.path.join(outdir, name + "_b.png"),
                                    np.clip(base, 0, 1))
    if normal and 'height' in layer:
        strength = layer.get('nstr', 1.6)
        nm = N.normal_from_height(np.clip(layer['height'], 0, 1), strength)
        out['normal'] = write_png_rgb(os.path.join(outdir, name + "_n.png"), nm)
    elif normal and 'normal' in layer:
        out['normal'] = write_png_rgb(os.path.join(outdir, name + "_n.png"),
                                      layer['normal'])
    if rough and ('rough' in layer or 'metal' in layer or 'ao' in layer):
        h, w = base.shape[:2]
        orm = np.zeros((h, w, 3), dtype=np.float32)
        orm[:, :, 0] = np.clip(layer.get('ao', np.ones((h, w))), 0, 1)
        orm[:, :, 1] = np.clip(layer.get('rough', np.full((h, w), 0.7)), 0, 1)
        orm[:, :, 2] = np.clip(layer.get('metal', np.zeros((h, w))), 0, 1)
        # ORM carries low-frequency variation only: downsize (cheap in WebGL too)
        maxs = 256
        if max(h, w) > maxs:
            f = maxs / float(max(h, w))
            nh, nw = max(8, int(round(h * f))), max(8, int(round(w * f)))
            orm = downsample_area(orm, nw, nh)
        out['orm'] = write_png_rgb(os.path.join(outdir, name + "_orm.png"), orm)
    return out


# ---------------------------------------------------------------------------
# shared building blocks
# ---------------------------------------------------------------------------

def _uv(w, h, scale=1.0):
    x, y = N.grid(w, h)
    return x / w * scale, y / h * scale


def grain(x, y, fine=1.0, seed=0, oct_=5):
    return N.fbm(x * 8 * fine, y * 8 * fine, octaves=oct_, seed=seed)


def pebble_field(x, y, cells=14, seed=0, jitter=0.85, flat=0.25, tile=True):
    """Height field of rounded pebbles/tiles separated by seams."""
    per = (int(cells), int(cells)) if tile else None
    d, fid = N.worley(x * cells, y * cells, seed=seed, jitter=jitter, period=per)
    shape = np.clip(1.0 - d * (1.0 / (1.0 - flat)), 0, 1)
    shape = shape ** 0.75
    col_v = (fid * 7.13) % 1.0
    return shape, col_v


def wood_rings(x, y, freq=3.0, warp=0.55, seed=0, thickness=0.5):
    wx, wy = N.warp(x, y, amount=warp, seed=seed)
    r = np.sqrt((wx * freq) ** 2 + (wy * freq * 0.35) ** 2)
    rings = np.sin(r * 6.2831 + N.fbm(wx * 3, wy * 3, 3, seed=seed + 4) * 4.0)
    rings = np.clip(rings * 0.5 + 0.5, 0, 1) ** (1.0 / max(thickness, 0.05))
    return rings


def cracks(x, y, cells=6, seed=0, width=0.06, octaves=2, amount=0.7):
    wx, wy = N.warp(x, y, amount=amount, seed=seed)
    d, fid = N.worley(wx * cells, wy * cells, seed=seed, jitter=0.9,
                      period=(int(cells), int(cells)))
    c = np.clip((d - width) / 0.25, 0, 1)
    fine = N.fbm(x * 30, y * 30, octaves, seed=seed + 9)
    return c, fine


# ---------------------------------------------------------------------------
# GROUND / EARTH
# ---------------------------------------------------------------------------

def tex_ground(w=1024, h=1024):
    x, y = _uv(w, h, 1.0)
    wx, wy = N.warp(x * 3.2, y * 3.2, amount=0.55, seed=11)
    moss = N.fbm(wx * 2.2, wy * 2.2, 5, seed=3)
    dry = N.fbm(wx * 1.1 + 4, wy * 1.1 - 2, 4, seed=17)
    fine = N.fbm(x * 70, y * 70, 4, seed=5)
    speck = (N.value2(x * 240, y * 240, seed=8) > 0.86).astype(float)

    m_green = N.ramp_fast(moss, [(0.0, (0.085, 0.115, 0.045)),
                                 (0.45, (0.115, 0.185, 0.062)),
                                 (0.75, (0.175, 0.265, 0.095)),
                                 (1.0, (0.245, 0.335, 0.135))])
    dirt = N.ramp_fast(fine, [(0.0, (0.115, 0.082, 0.055)),
                              (1.0, (0.20, 0.150, 0.100))])
    dryc = np.array((0.315, 0.265, 0.165))
    t_moss = N.clamp01((moss - 0.28) * 2.4)
    t_dry = N.clamp01((dry - 0.58) * 2.6)
    col = N.mix(dirt, m_green, t_moss[..., None])
    col = N.mix(col, dryc, (t_dry * (1 - t_moss * 0.75))[..., None] * 0.75)
    col *= (0.86 + 0.28 * fine[..., None])
    col += speck[..., None] * np.array((0.10, 0.10, 0.065)) * 0.5

    hgt = fine * 0.55 + moss * 0.25 + speck * 0.2
    rough = N.clamp01(0.92 - fine * 0.16 + (1 - t_moss) * 0.05)
    return {'base': col, 'height': hgt, 'nstr': 2.2, 'rough': rough,
            'ao': N.clamp01(0.72 + moss * 0.28)}


def tex_path_gravel(w=512, h=512):
    """Irregular flat stepping-stone paving with grit in the joints."""
    x, y = _uv(w, h, 1.0)
    shape, cid = pebble_field(x, y, cells=7, seed=23, jitter=0.8, flat=0.32)
    grit = N.fbm(x * 46, y * 46, 4, seed=31)
    wx, wy = N.warp(x * 6, y * 6, 0.4, seed=41)
    veins = N.fbm(wx * 3.5, wy * 3.5, 4, seed=44)
    tone = N.ramp_fast(cid, [(0.0, (0.255, 0.255, 0.245)),
                             (0.3, (0.335, 0.325, 0.305)),
                             (0.6, (0.40, 0.385, 0.355)),
                             (1.0, (0.475, 0.455, 0.415))])
    moss = N.clamp01((N.fbm(wx * 2.0 - 3, wy * 2.0 + 5, 4, seed=57) - 0.55) * 3.2)
    joint = 1.0 - shape
    col = tone * (0.8 + 0.4 * grit[..., None])
    col = N.mix(col, np.array((0.42, 0.40, 0.36)), (veins * 0.18)[..., None])
    col = N.mix(col, np.array((0.10, 0.185, 0.06)), (moss * 0.75)[..., None])
    col = N.mix(col, np.array((0.075, 0.07, 0.06)), (joint ** 1.5 * 0.85)[..., None])
    hgt = shape * 0.8 + grit * 0.3 - joint * 0.35
    rough = N.clamp01(0.85 - shape * 0.22 + moss * 0.1)
    return {'base': col, 'height': hgt, 'nstr': 3.0, 'rough': rough,
            'ao': N.clamp01(0.55 + shape * 0.45)}


def tex_zen_sand(w=512, h=512):
    x, y = _uv(w, h, 1.0)
    fine = N.fbm(x * 90, y * 90, 4, seed=61)
    med = N.fbm(x * 18, y * 18, 3, seed=67)
    col = N.ramp_fast(fine * 0.6 + med * 0.4,
                      [(0.0, (0.40, 0.375, 0.335)),
                       (0.5, (0.505, 0.475, 0.425)),
                       (1.0, (0.635, 0.605, 0.545))])
    rough = N.clamp01(0.95 - fine * 0.12)
    return {'base': col, 'height': fine * 0.7 + med * 0.3, 'nstr': 1.1,
            'rough': rough, 'ao': N.clamp01(0.85 + fine * 0.15)}


def tex_gravel_small(w=512, h=512):
    x, y = _uv(w, h, 1.0)
    shape, cid = pebble_field(x, y, cells=24, seed=71, jitter=0.95, flat=0.25)
    fine = N.fbm(x * 60, y * 60, 3, seed=73)
    tone = N.ramp_fast(cid * 0.7 + fine * 0.3,
                       [(0.0, (0.16, 0.155, 0.15)),
                        (0.35, (0.30, 0.29, 0.275)),
                        (0.7, (0.44, 0.425, 0.40)),
                        (1.0, (0.56, 0.545, 0.51))])
    col = tone * (0.78 + 0.44 * shape[..., None])
    hgt = shape * 0.9 + fine * 0.2
    return {'base': col, 'height': hgt, 'nstr': 3.4,
            'rough': N.clamp01(0.9 - shape * 0.3),
            'ao': N.clamp01(0.35 + shape * 0.65)}


# ---------------------------------------------------------------------------
# STONE
# ---------------------------------------------------------------------------

def tex_rock(w=512, h=512):
    x, y = _uv(w, h, 1.0)
    wx, wy = N.warp(x * 2.4, y * 2.4, amount=0.75, seed=83)
    big = N.fbm(wx * 2.6, wy * 2.6, 5, seed=89)
    strata = np.sin((wy * 7.0 + big * 2.4) * 6.2831) * 0.5 + 0.5
    cr, fine = cracks(x, y, cells=9, seed=97, width=0.045)
    micro = N.fbm(x * 66, y * 66, 4, seed=101)
    base = N.ramp_fast(big * 0.65 + strata * 0.2 + micro * 0.15,
                       [(0.0, (0.125, 0.128, 0.128)),
                        (0.35, (0.235, 0.238, 0.232)),
                        (0.65, (0.345, 0.345, 0.332)),
                        (1.0, (0.475, 0.470, 0.450))])
    col = N.mix(base, base * 0.45, ((1.0 - cr) * 0.75)[..., None])
    col *= (0.88 + 0.24 * micro[..., None])
    hgt = big * 0.45 + micro * 0.35 + strata * 0.12 + (1 - cr) * -0.4
    return {'base': col, 'height': hgt, 'nstr': 2.6,
            'rough': N.clamp01(0.9 - micro * 0.25 - big * 0.1),
            'ao': N.clamp01(0.55 + big * 0.35 + micro * 0.1)}


def tex_rock_mossy(w=512, h=512):
    rock = tex_rock(w, h)
    x, y = _uv(w, h, 1.0)
    wx, wy = N.warp(x * 3.4, y * 3.4, amount=0.8, seed=113)
    m = N.fbm(wx * 2.6, wy * 2.6, 5, seed=127)
    moss_amt = N.clamp01((m - 0.42) * 3.0)
    moss_col = N.ramp_fast(N.fbm(x * 34, y * 34, 3, seed=131),
                           [(0.0, (0.045, 0.115, 0.030)),
                            (0.5, (0.075, 0.185, 0.048)),
                            (1.0, (0.145, 0.285, 0.085))])
    col = N.mix(rock['base'], moss_col, moss_amt[..., None])
    hgt = rock['height'] * (1 - moss_amt * 0.5) + moss_amt * 0.35 + \
        N.fbm(x * 80, y * 80, 3, seed=137) * 0.18 * moss_amt
    return {'base': col, 'height': hgt, 'nstr': 2.4,
            'rough': N.clamp01(rock['rough'] * (1 - moss_amt * 0.35) + moss_amt * 0.1),
            'ao': N.clamp01(rock['ao'] * (1 - moss_amt * 0.2))}


def tex_slab(w=512, h=512):
    """Dressed stone blocks / paving with mortar joints."""
    x, y = _uv(w, h, 1.0)
    # running-bond-ish lattice with per-cell jitter
    per = (5, 8)
    cell_x, cell_id_x = N.worley(x * 5.0, y * 8.0, seed=139, jitter=0.15, period=per)
    shape, cid = N.worley(x * 5.0, y * 8.0, seed=149, jitter=0.05, period=per)
    grit = N.fbm(x * 52, y * 52, 4, seed=151)
    wx, wy = N.warp(x * 4, y * 4, 0.5, seed=157)
    blot = N.fbm(wx * 3.0, wy * 3.0, 4, seed=163)
    tone = N.ramp_fast(cid * 0.55 + blot * 0.45,
                       [(0.0, (0.20, 0.20, 0.195)),
                        (0.4, (0.30, 0.30, 0.29)),
                        (0.75, (0.395, 0.39, 0.37)),
                        (1.0, (0.485, 0.475, 0.445))])
    col = tone * (0.85 + 0.3 * grit[..., None])
    joint = N.clamp01((0.11 - cell_x) * 14.0)
    col = N.mix(col, np.array((0.10, 0.10, 0.092)), (joint * 0.8)[..., None])
    moss = N.clamp01((N.fbm(wx * 2.2 + 7, wy * 2.2 - 4, 4, seed=167) - 0.6) * 3.5)
    col = N.mix(col, np.array((0.085, 0.165, 0.05)), (moss * 0.6 * (0.4 + joint))[..., None])
    hgt = (1 - joint) * 0.6 + grit * 0.28 - joint * 0.5
    return {'base': col, 'height': hgt, 'nstr': 2.6,
            'rough': N.clamp01(0.82 - grit * 0.12 + joint * 0.12),
            'ao': N.clamp01(0.5 + (1 - joint) * 0.5)}


def tex_moss(w=256, h=256):
    x, y = _uv(w, h, 1.0)
    f = N.fbm(x * 26, y * 26, 5, seed=173)
    clump = N.fbm(x * 7, y * 7, 4, seed=179)
    col = N.ramp_fast(f * 0.6 + clump * 0.4,
                      [(0.0, (0.035, 0.085, 0.022)),
                       (0.4, (0.065, 0.155, 0.038)),
                       (0.75, (0.115, 0.245, 0.070)),
                       (1.0, (0.20, 0.345, 0.115))])
    return {'base': col, 'height': f * 0.8 + clump * 0.2, 'nstr': 2.8,
            'rough': N.clamp01(0.95 - f * 0.1), 'ao': N.clamp01(0.55 + f * 0.45)}


# ---------------------------------------------------------------------------
# WOOD
# ---------------------------------------------------------------------------

def tex_wood(w=512, h=512, dark=False, painted=False, plank=True):
    x, y = _uv(w, h, 1.0)
    rings = wood_rings(x * 1.0, y * 1.0, freq=2.2, warp=0.9, seed=181)
    fib = N.fbm(x * 3.0, y * 150, 4, seed=191)
    wx, wy = N.warp(x * 2, y * 2, 0.5, seed=197)
    blot = N.fbm(wx * 2.5, wy * 2.5, 4, seed=199)
    if dark:
        base = N.ramp_fast(rings * 0.55 + fib * 0.3 + blot * 0.15,
                           [(0.0, (0.052, 0.034, 0.024)),
                            (0.45, (0.085, 0.056, 0.038)),
                            (0.8, (0.135, 0.090, 0.060)),
                            (1.0, (0.185, 0.128, 0.086))])
    else:
        base = N.ramp_fast(rings * 0.5 + fib * 0.3 + blot * 0.2,
                           [(0.0, (0.175, 0.105, 0.058)),
                            (0.4, (0.275, 0.175, 0.100)),
                            (0.75, (0.395, 0.265, 0.158)),
                            (1.0, (0.52, 0.375, 0.235))])
    hgt = fib * 0.5 + rings * 0.3
    rough = N.clamp01(0.72 - rings * 0.12 + fib * 0.16)
    if plank:
        # horizontal joint lines every 1/4
        j = np.abs(((y * 4.0) % 1.0) - 0.5) * 2.0
        joint = N.clamp01((0.94 - j) * 22.0)
        base = N.mix(base, base * 0.35, (joint * 0.8)[..., None])
        hgt = hgt - joint * 0.6
        rough = N.clamp01(rough + joint * 0.12)
    if painted:
        # vermilion lacquer: colour from base luminance, worn edges reveal wood
        lum = N.luma(base)
        paint = N.ramp_fast(lum * 0.5 + blot * 0.5,
                            [(0.0, (0.355, 0.048, 0.032)),
                             (0.45, (0.545, 0.082, 0.048)),
                             (0.8, (0.665, 0.135, 0.070)),
                             (1.0, (0.755, 0.215, 0.115))])
        wear = N.clamp01((N.fbm(wx * 8.0, wy * 1.6, 4, seed=211) - 0.62) * 4.0)
        dust = N.clamp01((N.fbm(wx * 2.4 - 9, wy * 2.4 + 3, 4, seed=223) - 0.66) * 3.0)
        col = N.mix(paint, base * 1.05, (wear * 0.75)[..., None])
        col = N.mix(col, np.array((0.46, 0.42, 0.35)), (dust * 0.22)[..., None])
        return {'base': col, 'height': hgt * 0.4 + wear * 0.12, 'nstr': 1.2,
                'rough': N.clamp01(0.42 + wear * 0.32 + dust * 0.2),
                'ao': N.clamp01(0.82 + lum * 0.18)}
    return {'base': base, 'height': hgt, 'nstr': 2.6, 'rough': rough,
            'ao': N.clamp01(0.78 + N.luma(base) * 0.22)}


def tex_bark(w=512, h=512, kind='sakura'):
    x, y = _uv(w, h, 1.0)
    if kind == 'sakura':
        # grey-brown cherry bark: horizontal lenticels + purple sheen
        band = N.fbm(x * 2.0, y * 26.0, 4, seed=227)
        lent = N.fbm(x * 40.0, y * 2.6, 3, seed=229)
        deep = N.fbm(x * 5.0, y * 9.0, 4, seed=233)
        col = N.ramp_fast(band * 0.5 + deep * 0.5,
                          [(0.0, (0.075, 0.058, 0.052)),
                           (0.4, (0.155, 0.115, 0.098)),
                           (0.75, (0.245, 0.190, 0.160)),
                           (1.0, (0.345, 0.280, 0.235))])
        col = N.mix(col, np.array((0.30, 0.155, 0.145)),
                    (N.clamp01((lent - 0.62) * 4.0) * 0.5)[..., None])
        hgt = band * 0.35 + lent * 0.2 + deep * 0.25
        rings = None
    elif kind == 'pine':
        wx, wy = N.warp(x * 3.0, y * 3.0, 0.7, seed=239)
        plate, pid = N.worley(wx * 7.0, wy * 13.0, seed=241, jitter=0.8,
                              period=(7, 13))
        deep = N.fbm(x * 3.0, y * 22.0, 5, seed=251)
        col = N.ramp_fast(pid * 0.5 + deep * 0.5,
                          [(0.0, (0.055, 0.035, 0.025)),
                           (0.35, (0.115, 0.072, 0.048)),
                           (0.7, (0.205, 0.135, 0.085)),
                           (1.0, (0.315, 0.220, 0.145))])
        col = N.mix(col, np.array((0.028, 0.020, 0.016)),
                    (N.clamp01((0.18 - plate) * 9.0) * 0.9)[..., None])
        hgt = deep * 0.5 + plate * 0.5
    else:  # maple / generic grey bark
        wx, wy = N.warp(x * 2.2, y * 2.2, 0.6, seed=257)
        f = N.fbm(wx * 4.0, wy * 20.0, 5, seed=263)
        col = N.ramp_fast(f, [(0.0, (0.085, 0.082, 0.076)),
                              (0.5, (0.185, 0.178, 0.162)),
                              (1.0, (0.325, 0.315, 0.290))])
        hgt = f * 0.8
    return {'base': N.asbase(col) if hasattr(N, 'asbase') else col,
            'height': hgt, 'nstr': 2.9,
            'rough': N.clamp01(0.88 - N.luma(col) * 0.25)}


def tex_bamboo(w=512, h=256):
    x, y = _uv(w, h, 1.0)
    fib = N.fbm(x * 2.0, y * 120.0, 4, seed=269)
    streak = N.fbm(x * 34.0, y * 1.5, 3, seed=271)
    col = N.ramp_fast(fib * 0.4 + streak * 0.6,
                      [(0.0, (0.155, 0.215, 0.048)),
                       (0.4, (0.285, 0.395, 0.095)),
                       (0.75, (0.455, 0.575, 0.165)),
                       (1.0, (0.615, 0.705, 0.295))])
    # nodes: dark rings along Y (y = length axis)
    node = N.clamp01(1.0 - np.abs(((y * 4.0) % 1.0) - 0.5) * 26.0)
    col = N.mix(col, np.array((0.135, 0.195, 0.055)), (node * 0.8)[..., None])
    col = N.mix(col, np.array((0.55, 0.60, 0.30)),
                (N.clamp01(node - 0.55) * 0.5)[..., None])
    hgt = fib * 0.3 + node * 0.5
    return {'base': col, 'height': hgt, 'nstr': 1.3,
            'rough': N.clamp01(0.55 + fib * 0.12 + node * 0.15)}


# ---------------------------------------------------------------------------
# CERAMIC / PLASTER / METAL
# ---------------------------------------------------------------------------

def tex_roof_tile(w=512, h=512, rows=8):
    """Onigawara-style panelling: round-tile ridges between flat tiles.

    u across the roof (tile columns), v down the slope (courses).
    """
    x, y = _uv(w, h, 1.0)
    cols = 8
    # column profile: half-round tile in the middle of each column, flat gutter
    cx = (x * cols) % 1.0
    roundness = np.clip(np.sin(cx * math.pi) ** 0.7, 0, 1)
    course = (y * rows) % 1.0
    overlap = np.clip((course - 0.06) * 8.0, 0, 1)
    edge = N.clamp01(1.0 - np.abs(course - 1.0) * 16.0)
    grit = N.fbm(x * 70, y * 70, 4, seed=281)
    wx, wy = N.warp(x * 4, y * 4, 0.45, seed=283)
    blot = N.fbm(wx * 3.0, wy * 3.0, 4, seed=293)
    tone = N.ramp_fast(blot * 0.6 + grit * 0.4,
                       [(0.0, (0.040, 0.048, 0.064)),
                        (0.35, (0.078, 0.092, 0.118)),
                        (0.7, (0.132, 0.152, 0.185)),
                        (1.0, (0.215, 0.240, 0.280))])
    # weathering: pale lichen streaks down the slope
    lich = N.clamp01((N.fbm(wx * 1.6, wy * 7.0 + 3, 4, seed=307) - 0.58) * 3.4)
    col = N.mix(tone, np.array((0.185, 0.205, 0.185)), (lich * 0.4)[..., None])
    col *= (0.72 + 0.5 * roundness[..., None])          # rounded tiles catch light
    col = N.mix(col, col * 0.55, (edge * 0.5)[..., None])
    hgt = roundness * 0.75 - edge * 0.35 + grit * 0.18 + overlap * 0.08
    return {'base': col, 'height': hgt, 'nstr': 2.4,
            'rough': N.clamp01(0.34 + (1 - roundness) * 0.18 + grit * 0.2 + lich * 0.3),
            'ao': N.clamp01(0.45 + roundness * 0.45 + overlap * 0.1)}


def tex_plaster(w=256, h=256):
    x, y = _uv(w, h, 1.0)
    f = N.fbm(x * 34, y * 34, 4, seed=311)
    swipe = N.fbm(x * 5.0, y * 5.0, 4, seed=313)
    col = N.ramp_fast(f * 0.4 + swipe * 0.6,
                      [(0.0, (0.485, 0.435, 0.360)),
                       (0.45, (0.615, 0.565, 0.480)),
                       (1.0, (0.775, 0.735, 0.650))])
    dirt = N.clamp01((N.fbm(x * 8.0, y * 3.0, 4, seed=317) - 0.6) * 3.0)
    col = N.mix(col, np.array((0.30, 0.275, 0.225)), (dirt * 0.3)[..., None])
    return {'base': col, 'height': f * 0.6 + swipe * 0.2, 'nstr': 1.1,
            'rough': N.clamp01(0.85 - f * 0.1), 'ao': N.clamp01(0.85 + f * 0.15)}


def tex_metal(w=128, h=128, kind='gold'):
    x, y = _uv(w, h, 1.0)
    f = N.fbm(x * 22, y * 22, 4, seed=331)
    brushed = N.fbm(x * 90, y * 3.0, 3, seed=337)
    if kind == 'gold':
        col = N.ramp_fast(f * 0.5 + brushed * 0.5,
                          [(0.0, (0.485, 0.315, 0.085)),
                           (0.4, (0.745, 0.545, 0.185)),
                           (0.75, (0.915, 0.755, 0.315)),
                           (1.0, (1.0, 0.915, 0.585))])
        rough = N.clamp01(0.18 + f * 0.14)
    elif kind == 'bronze':
        col = N.ramp_fast(f * 0.6 + brushed * 0.4,
                          [(0.0, (0.075, 0.062, 0.048)),
                           (0.45, (0.185, 0.145, 0.105)),
                           (1.0, (0.335, 0.265, 0.185))])
        verd = N.clamp01((N.fbm(x * 9.0, y * 9.0, 4, seed=349) - 0.62) * 3.4)
        col = N.mix(col, np.array((0.115, 0.295, 0.235)), (verd * 0.55)[..., None])
        rough = N.clamp01(0.34 + f * 0.3)
    else:  # dark iron
        col = N.ramp_fast(f, [(0.0, (0.028, 0.028, 0.032)),
                              (1.0, (0.105, 0.105, 0.115))])
        rough = N.clamp01(0.45 + f * 0.3)
    return {'base': col, 'height': f * 0.3, 'nstr': 0.5, 'rough': rough,
            'metal': np.ones((h, w)) * (1.0 if kind != 'iron' else 0.9),
            'ao': N.clamp01(0.85 + f * 0.15)}


def tex_mountain(w=256, h=256):
    x, y = _uv(w, h, 1.0)
    f = N.fbm(x * 9, y * 9, 5, seed=353)
    forest = N.fbm(x * 40, y * 20, 3, seed=359)
    col = N.ramp_fast(f * 0.7 + forest * 0.3,
                      [(0.0, (0.075, 0.105, 0.115)),
                       (0.45, (0.115, 0.155, 0.155)),
                       (1.0, (0.215, 0.255, 0.245))])
    return {'base': col, 'height': f * 0.6, 'nstr': 1.4,
            'rough': np.full((h, w), 0.95)}


# ---------------------------------------------------------------------------
# WATER
# ---------------------------------------------------------------------------

def tex_water_normal(w=512, h=512):
    """Tileable ripple normal field (also used as a scrolling map in WebGL)."""
    x, y = _uv(w, h, 1.0)
    p = (x * 1.0, y * 1.0)
    hgt = np.zeros((h, w))
    rng = np.random.default_rng(7)
    for i in range(22):
        fx = int(3 + rng.integers(0, 7))
        fy = int(3 + rng.integers(0, 7))
        ph = rng.uniform(0, 6.28)
        amp = rng.uniform(0.25, 1.0) / (fx + fy)
        hgt += np.sin(x * 6.2831 * fx + ph) * np.sin(y * 6.2831 * fy + ph * 1.7) * amp
    fine = N.value2(x * 48, y * 48, seed=371, period=(48, 48)) * 0.55
    fine += N.value2(x * 96, y * 96, seed=373, period=(96, 96)) * 0.25
    hgt = N.clamp01(hgt * 1.15 + 0.5) * 0.8 + fine * 0.35
    nm = N.normal_from_height(hgt, strength=2.6)
    return {'base': np.full((h, w, 3), 0.5), 'normal': nm,
            'rough': np.full((h, w), 0.045), 'height': hgt, 'nstr': 1.0}


# ---------------------------------------------------------------------------
# KOI
# ---------------------------------------------------------------------------

def tex_koi(w=256, h=256, variant=0):
    """Koi skin: white/orange base with red and black patterned patches."""
    x, y = _uv(w, h, 1.0)
    mx = 0.5 - np.abs(x - 0.5)          # mirrored u -> seamless body wrap
    wx, wy = N.warp(mx * 5.2, y * 2.6, amount=0.9, seed=391)
    pat = N.fbm(wx * 2.4, wy * 3.6, 5, seed=397)
    pat2 = N.fbm(wx * 4.2 + 3, wy * 5.0 - 2, 4, seed=401)
    scales = N.fbm(mx * 180, y * 60, 3, seed=409)
    if variant == 0:      # kohaku: white body, red plates
        body = np.array((0.88, 0.86, 0.82))
        patch = N.ramp_fast(pat2, [(0.0, (0.48, 0.045, 0.03)),
                                   (1.0, (0.75, 0.135, 0.055))])
        amt = N.clamp01((pat - 0.52) * 4.2)
        col = N.mix(body, patch, amt[..., None])
    elif variant == 1:    # showa: black body, white + red markings
        body = np.array((0.035, 0.035, 0.042))
        white = N.clamp01((pat2 - 0.55) * 4.0)
        red = N.clamp01((pat - 0.60) * 4.0)
        col = N.mix(body, np.array((0.82, 0.80, 0.76)), white[..., None])
        col = N.mix(col, np.array((0.55, 0.075, 0.04)), (red * (1 - white * 0.7))[..., None])
    elif variant == 2:    # ogon: solid metallic orange
        col = N.ramp_fast(pat * 0.5 + scales * 0.5,
                          [(0.0, (0.55, 0.215, 0.035)),
                           (0.5, (0.83, 0.435, 0.075)),
                           (1.0, (0.98, 0.755, 0.32))])
    else:                 # benigoi / pale gold
        col = N.ramp_fast(pat, [(0.0, (0.32, 0.155, 0.10)),
                                (0.6, (0.66, 0.52, 0.30)),
                                (1.0, (0.90, 0.84, 0.62))])
    col *= (0.86 + 0.3 * scales[..., None])
    belly = N.clamp01((y - 0.62) * 3.0)
    col = N.mix(col, np.array((0.80, 0.78, 0.72)), (belly * 0.45)[..., None])
    rough = N.clamp01(0.30 - scales * 0.1 + belly * 0.1)
    return {'base': col, 'height': scales * 0.5, 'nstr': 0.7, 'rough': rough}


# ---------------------------------------------------------------------------
# PLANT SPRITES (RGBA)
# ---------------------------------------------------------------------------

def _sp(w, h):
    x, y = N.grid(w, h)
    return x / (w - 1), y / (h - 1)


def sprite_petal(w=128, h=128):
    x, y = _sp(w, h)
    cx, cy = 0.5, 0.52
    dx, dy = x - cx, (y - cy) * 1.15
    r = np.sqrt(dx * dx + dy * dy)
    a = np.arctan2(dy, dx)
    # petal: notch at the tip
    prof = 0.30 * (1.0 - np.clip(np.abs(dy) * 1.9, 0, 1) ** 1.6)
    rr = prof * (1.0 + 0.12 * np.sin(a * 2))
    notch = np.clip((dx - 0.16) * 14.0, 0, 1) * (np.abs(dy) < 0.05)
    m = N.clamp01((rr - r) * 26.0) * (1 - notch * 0.95)
    m *= np.clip((y - 0.05) * 20, 0, 1)
    vein = 0.5 + 0.5 * np.sin((a * 6 + r * 30))
    col = N.ramp_fast(r * 2.4, [(0.0, (1.0, 0.93, 0.94)),
                                (0.45, (0.99, 0.78, 0.83)),
                                (1.0, (0.93, 0.52, 0.62))])
    col = N.mix(col, np.array((0.98, 0.88, 0.90)), (vein * 0.2)[..., None])
    return {'base': col, 'alpha': m, 'rough': np.full((h, w), 0.55)}


def sprite_blossom_cluster(w=256, h=256, flowers=24):
    """A dense clump of five-petal cherry blossoms with buds and a few stamens."""
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    col = np.zeros((h, w, 3))
    rng = np.random.default_rng(11)
    for i in range(flowers):
        px = rng.uniform(0.14, 0.86)
        py = rng.uniform(0.10, 0.90)
        s = rng.uniform(0.105, 0.185)
        rot = rng.uniform(0, 6.28)
        open_ = rng.uniform(0.55, 1.0)
        dx, dy = (x - px), (y - py)
        ca, sa = math.cos(rot), math.sin(rot)
        ux = dx * ca - dy * sa
        uy = dx * sa + dy * ca
        ang = np.arctan2(uy, ux)
        rr = np.sqrt(ux * ux + uy * uy)
        if open_ > 0.72:      # five petals
            shape = 0.5 + 0.5 * np.cos(ang * 5.0)
            pet = N.clamp01((s * (0.55 + 0.45 * shape) - rr) / (s * 0.28))
            pet *= N.clamp01((rr - s * 0.10) / (s * 0.2))
            tone = N.ramp_fast(rr / s, [(0.0, (1.0, 0.955, 0.94)),
                                        (0.55, (1.0, 0.83, 0.87)),
                                        (1.0, (0.945, 0.585, 0.68))])
        else:                  # round bud
            pet = N.clamp01((s * 0.5 - rr) / (s * 0.2))
            tone = np.array((0.87, 0.44, 0.53)) * np.ones((h, w, 3))
        m = pet
        wgt = m * (1.0 - alpha)
        col = col + (tone - col) * np.clip(wgt, 0, 1)[..., None]
        alpha = np.clip(alpha + m, 0, 1)
        # stamens
        if open_ > 0.8:
            d = np.sqrt(dx * dx + dy * dy)
            cen = N.clamp01((s * 0.16 - d) / (s * 0.06))
            col = col + (np.array((0.95, 0.78, 0.25)) - col) * np.clip(cen, 0, 1)[..., None]
            alpha = np.clip(alpha + cen, 0, 1)
    # soft depth shading
    sh = 0.72 + 0.28 * N.fbm(x * 6, y * 6, 3, seed=23)
    col *= sh[..., None]
    alpha = N.clamp01(alpha * 1.05)
    alpha *= N.clamp01((1.0 - N.radial(w, h) * 0.62) * 6.0)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.5)}


def sprite_maple_leaf(w=256, h=256):
    x, y = _sp(w, h)
    dx, dy = x - 0.5, y - 0.44
    r = np.sqrt(dx * dx + dy * dy * 1.15)
    a = np.arctan2(dy, dx)
    lobes = 5 + 2 * np.abs(np.cos(a * 2.5))
    shape = 0.335 * (0.55 + 0.45 * np.abs(np.cos(a * 2.5)) ** 0.55)
    shape -= 0.10 * np.clip(np.cos(a * 2.5 + math.pi), 0, 1)  # sinuses
    m = N.clamp01((shape - r) * 34.0)
    # serrated edge
    serr = 0.5 + 0.5 * np.sin(a * 26.0)
    m *= N.clamp01(0.35 + 0.65 * (1 - serr * N.clamp01((r - shape * 0.72) * 30.0)))
    # stem
    stem = N.clamp01((0.010 - np.abs(dx)) * 250.0) * N.clamp01((0.05 - (y - 0.16)) * 40.0)
    m = np.clip(m + stem * (1 - m), 0, 1) * np.clip((y - 0.06) * 24, 0, 1)
    vein = 0.5 + 0.5 * np.sin(a * 5.0 + r * 8.0)
    col = N.ramp_fast(r * 2.6 + N.fbm(x * 20, y * 20, 3, seed=31) * 0.35,
                      [(0.0, (0.42, 0.075, 0.035)),
                       (0.35, (0.615, 0.085, 0.045)),
                       (0.7, (0.735, 0.145, 0.055)),
                       (1.0, (0.45, 0.055, 0.045))])
    col = N.mix(col, np.array((0.80, 0.45, 0.08)), (vein * 0.14)[..., None])
    return {'base': col, 'alpha': m, 'rough': np.full((h, w), 0.45)}


def sprite_pine_needles(w=256, h=128, n=150):
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    rng = np.random.default_rng(5)
    col = np.zeros((h, w, 3))
    for i in range(n):
        px, py = rng.uniform(0.05, 0.95), rng.uniform(0.15, 0.95)
        ang = rng.uniform(-0.55, 0.55) + (math.pi / 2 if rng.random() < 0.5 else -math.pi / 2)
        ln = rng.uniform(0.16, 0.46)
        wd = rng.uniform(0.006, 0.011)
        ca, sa = math.cos(ang), math.sin(ang)
        ux = (x - px) * ca + (y - py) * sa
        uy = -(x - px) * sa + (y - py) * ca
        taper = 1.0 - N.clamp01(ux / ln)
        m = N.clamp01((wd * (0.35 + 0.65 * taper) - np.abs(uy)) * 300.0) * \
            N.clamp01((ux + wd * 4) * 200.0) * N.clamp01((ln - ux) * 12.0)
        tone = N.ramp_fast(rng.uniform(0, 1) * np.ones((h, w)),
                           [(0.0, (0.020, 0.062, 0.022)),
                            (0.5, (0.042, 0.125, 0.038)),
                            (1.0, (0.105, 0.235, 0.075))])
        wgt = np.clip(m * (1 - alpha), 0, 1)
        col = col + (tone - col) * wgt[..., None]
        alpha = np.clip(alpha + m, 0, 1)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.6)}


def sprite_bamboo_leaves(w=256, h=128, n=22):
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    col = np.zeros((h, w, 3))
    rng = np.random.default_rng(17)
    for i in range(n):
        px, py = rng.uniform(0.0, 0.25), rng.uniform(0.25, 0.75)
        ang = rng.uniform(-0.75, 0.55)
        ln = rng.uniform(0.45, 0.95)
        wd = rng.uniform(0.035, 0.075)
        ca, sa = math.cos(ang), math.sin(ang)
        ux = (x - px) * ca + (y - py) * sa
        uy = -(x - px) * sa + (y - py) * ca
        taper = np.sin(N.clamp01(ux / ln) * math.pi) ** 0.6
        m = N.clamp01((wd * (0.25 + 0.75 * taper) - np.abs(uy)) * 90.0) * \
            N.clamp01(ux * 120.0) * N.clamp01((ln - ux) * 40.0)
        tone = N.ramp_fast(rng.uniform(0, 1) * np.ones((h, w)),
                           [(0.0, (0.055, 0.135, 0.030)),
                            (0.5, (0.145, 0.315, 0.065)),
                            (1.0, (0.385, 0.575, 0.145))])
        wgt = np.clip(m * (1 - alpha), 0, 1)
        col = col + (tone - col) * wgt[..., None]
        alpha = np.clip(alpha + m, 0, 1)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.5)}


def sprite_grass(w=128, h=128, n=22, autumn=0.25):
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    col = np.zeros((h, w, 3))
    rng = np.random.default_rng(29)
    for i in range(n):
        px = rng.uniform(0.15, 0.85)
        hgt = rng.uniform(0.45, 0.98)
        bend = rng.uniform(-0.28, 0.28)
        wd = rng.uniform(0.020, 0.042)
        t = (y) / hgt
        cxp = px + bend * t * t
        d = np.abs(x - cxp)
        m = N.clamp01((wd * (1.0 - N.clamp01(t) ** 1.4) - d) * 200.0) * \
            N.clamp01(t * 30.0) * N.clamp01((1.0 - t) * 22.0)
        g = rng.uniform(0, 1)
        tone = N.ramp_fast(g * np.ones((h, w)) * (1 - autumn) +
                           (1 - t) * autumn,
                           [(0.0, (0.045, 0.115, 0.028)),
                            (0.45, (0.115, 0.245, 0.055)),
                            (0.8, (0.335, 0.425, 0.115)),
                            (1.0, (0.545, 0.505, 0.205))])
        wgt = np.clip(m * (1 - alpha), 0, 1)
        col = col + (tone - col) * wgt[..., None]
        alpha = np.clip(alpha + m, 0, 1)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.65)}


def sprite_fern(w=256, h=128):
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    col = np.zeros((h, w, 3))
    rng = np.random.default_rng(37)
    for i in range(5):
        base_x = 0.12 + i * 0.19
        ang = -math.pi / 2 + rng.uniform(-0.5, 0.5)
        ln = rng.uniform(0.6, 0.95)
        ca, sa = math.cos(ang), math.sin(ang)
        for j in range(18):
            t = j / 17.0
            px = base_x + ca * ln * t
            py = 0.05 + abs(sa) * ln * t + 0.10 * math.sin(t * 3.0)
            if px > 1.02 or py > 1.02:
                continue
            leaf_w = 0.045 * (1.0 - t * 0.75)
            la = rng.uniform(-1.1, 1.1) + ang
            lca, lsa = math.cos(la), math.sin(la)
            dx, dy = x - px, y - py
            ux = dx * lca + dy * lsa
            uy = -dx * lsa + dy * lca
            m = N.clamp01((leaf_w * (1 - N.clamp01(ux / 0.11) ** 2) - abs(uy)) * 130.0) * \
                N.clamp01((0.11 - abs(ux)) * 20.0)
            tone = N.ramp_fast(t * np.ones((h, w)),
                               [(0.0, (0.035, 0.105, 0.028)),
                                (1.0, (0.115, 0.265, 0.075))])
            wgt = np.clip(m * (1 - alpha), 0, 1)
            col = col + (tone - col) * wgt[..., None]
            alpha = np.clip(alpha + m, 0, 1)
    # central rachis
    alpha = np.clip(alpha, 0, 1)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.55)}


def sprite_lily(w=256, h=256):
    x, y = _sp(w, h)
    dx, dy = x - 0.5, y - 0.5
    r = np.sqrt(dx * dx + dy * dy)
    a = np.arctan2(dy, dx)
    notch = N.clamp01((dx - 0.02) * 9.0) * (np.abs(dy) < 0.055 + (dx - 0.05) * 0.25)
    wob = 1.0 + 0.045 * np.sin(a * 9.0) + 0.03 * np.sin(a * 3.0 + 1.2)
    m = N.clamp01((0.46 * wob - r) * 40.0) * (1 - notch)
    vein = np.abs(np.sin(a * 9.0))
    col = N.ramp_fast(r * 2.0 + N.fbm(x * 16, y * 16, 3, seed=43) * 0.3,
                      [(0.0, (0.075, 0.185, 0.055)),
                       (0.5, (0.105, 0.295, 0.085)),
                       (1.0, (0.185, 0.415, 0.125))])
    col = N.mix(col, np.array((0.28, 0.475, 0.155)), (vein * 0.25)[..., None])
    col *= 0.8 + 0.4 * N.fbm(x * 8, y * 8, 4, seed=47)[..., None]
    return {'base': col, 'alpha': m, 'rough': np.full((h, w), 0.28)}


def sprite_reed(w=128, h=256, n=16):
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    col = np.zeros((h, w, 3))
    rng = np.random.default_rng(53)
    for i in range(n):
        px = rng.uniform(0.2, 0.8)
        hgt = rng.uniform(0.6, 1.0)
        bend = rng.uniform(-0.2, 0.2)
        wd = rng.uniform(0.014, 0.026)
        t = y / hgt
        cxp = px + bend * t * t
        m = N.clamp01((wd * (1 - N.clamp01(t) ** 2) - np.abs(x - cxp)) * 250.0) * \
            N.clamp01(t * 40.0) * N.clamp01((1 - t) * 30.0)
        tone = N.ramp_fast(np.ones((h, w)) * rng.uniform(0, 1),
                           [(0.0, (0.075, 0.155, 0.045)),
                            (1.0, (0.255, 0.405, 0.105))])
        wgt = np.clip(m * (1 - alpha), 0, 1)
        col = col + (tone - col) * wgt[..., None]
        alpha = np.clip(alpha + m, 0, 1)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.6)}


def sprite_leaf_ball(w=128, h=128, tint=(0.10, 0.255, 0.06), n=70):
    """Generic dense foliage clump card for distant trees."""
    x, y = _sp(w, h)
    alpha = np.zeros((h, w))
    col = np.zeros((h, w, 3))
    rng = np.random.default_rng(61)
    tint = np.array(tint)
    for i in range(n):
        px, py = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
        r = rng.uniform(0.05, 0.13)
        dx, dy = x - px, y - py
        d = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)
        shape = r * (0.7 + 0.3 * np.abs(np.cos(ang * 3 + rng.uniform(0, 3))))
        m = N.clamp01((shape - d) * 24.0)
        tone = tint * (0.6 + 0.9 * rng.uniform(0, 1))
        wgt = np.clip(m * (1 - alpha), 0, 1)
        col = col + (tone - col) * wgt[..., None]
        alpha = np.clip(alpha + m, 0, 1)
    alpha *= N.clamp01((1.0 - N.radial(w, h) * 0.55) * 7.0)
    return {'base': col, 'alpha': alpha, 'rough': np.full((h, w), 0.65)}
