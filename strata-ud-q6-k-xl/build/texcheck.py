#!/usr/bin/env python3
"""Texture sanity check + contact sheet (runs outside Blender)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from gen import textures as T, noise as N

ITEMS = [
    ('ground', lambda: T.tex_ground()),
    ('pathstone', lambda: T.tex_path_gravel()),
    ('zensand', lambda: T.tex_zen_sand()),
    ('gravel', lambda: T.tex_gravel_small()),
    ('rock', lambda: T.tex_rock()),
    ('rockmoss', lambda: T.tex_rock_mossy()),
    ('slab', lambda: T.tex_slab()),
    ('moss', lambda: T.tex_moss()),
    ('wood', lambda: T.tex_wood()),
    ('wooddark', lambda: T.tex_wood(dark=True)),
    ('lacquer', lambda: T.tex_wood(painted=True)),
    ('barksakura', lambda: T.tex_bark(kind='sakura')),
    ('barkpine', lambda: T.tex_bark(kind='pine')),
    ('barkmaple', lambda: T.tex_bark(kind='maple')),
    ('bamboo', lambda: T.tex_bamboo()),
    ('rooftile', lambda: T.tex_roof_tile()),
    ('plaster', lambda: T.tex_plaster()),
    ('gold', lambda: T.tex_metal(kind='gold')),
    ('bronze', lambda: T.tex_metal(kind='bronze')),
    ('mountain', lambda: T.tex_mountain()),
    ('water', lambda: T.tex_water_normal()),
    ('koi0', lambda: T.tex_koi(variant=0)),
    ('koi1', lambda: T.tex_koi(variant=1)),
    ('koi2', lambda: T.tex_koi(variant=2)),
    ('sakura', lambda: T.sprite_blossom_cluster()),
    ('maple', lambda: T.sprite_maple_leaf()),
    ('pine', lambda: T.sprite_pine_needles()),
    ('bambooleaf', lambda: T.sprite_bamboo_leaves()),
    ('grass', lambda: T.sprite_grass()),
    ('fern', lambda: T.sprite_fern()),
    ('petal', lambda: T.sprite_petal()),
    ('lily', lambda: T.sprite_lily()),
    ('reed', lambda: T.sprite_reed()),
    ('leafball', lambda: T.sprite_leaf_ball()),
]

CELL = 128


def main():
    tile = 4  # 4x4 tiles per sprite for wrap checking
    rows = (len(ITEMS) + 7) // 8
    sheet = Image.new('RGB', (8 * CELL * 2, rows * CELL), (30, 30, 32))
    for idx, (name, fn) in enumerate(ITEMS):
        d = fn()
        b = np.clip(d['base'], 0, 1)
        a = d.get('alpha')
        img = np.ones(list(b.shape[:2]) + [4])
        img[:, :, :3] = b
        if a is not None:
            img[:, :, 3] = np.clip(a, 0, 1)
        # composite over mid grey for alpha visibility
        bg = np.full_like(img[:, :, :3], 0.32)
        comp = img[:, :, :3] * img[:, :, 3:] + bg * (1 - img[:, :, 3:])
        im = Image.fromarray((comp * 255 + .5).astype(np.uint8))
        # 2x2 tiled version to inspect seams
        t2 = im.resize((CELL // 2, CELL // 2))
        quad = Image.new('RGB', (CELL, CELL))
        for i in range(2):
            for j in range(2):
                quad.paste(t2, (i * CELL // 2, j * CELL // 2))
        sheet.paste(im.resize((CELL, CELL)), ((idx % 8) * CELL * 2, (idx // 8) * CELL))
        sheet.paste(quad, ((idx % 8) * CELL * 2 + CELL, (idx // 8) * CELL))
        # stats
        s = "%-12s base mean=%s std=%.3f" % (name, np.round(b.reshape(-1, 3).mean(0), 3), float(b.std()))
        h = d.get('height')
        if h is not None:
            nm = N.normal_from_height(np.clip(h, 0, 1), d.get('nstr', 1.6))
            dev = np.abs(nm.astype(float) / 255. - np.array([.5, .5, 1.])).max(axis=2)
            s += " hstd=%.3f nrmdev p50=%.3f p99=%.3f" % (
                h.std(), np.percentile(dev, 50), np.percentile(dev, 99))
        if a is not None:
            s += " alpha cov(>0.5)=%.2f" % (a > 0.5).mean()
        # tileability of base colour: difference across wrap edge
        ed = float(np.abs(b[:, 0] - b[:, -1]).mean() + np.abs(b[0] - b[-1]).mean()) / 2
        s += " wrapdiff=%.3f" % ed
        print(s)
    out = os.path.join(os.path.dirname(__file__), 'texsheet.png')
    sheet.save(out)
    print("contact sheet ->", out)


if __name__ == '__main__':
    main()
