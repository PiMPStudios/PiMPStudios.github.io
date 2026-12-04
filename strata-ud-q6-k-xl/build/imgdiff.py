"""Frame-to-frame difference of two screenshots: proves the scene animates.

    A=/tmp/f1.png B=/tmp/f2.png blender --background --python build/imgdiff.py
"""
import os
import bpy
import numpy as np

a_path, b_path = os.environ["A"], os.environ["B"]
imgs = [bpy.data.images.load(p) for p in (a_path, b_path)]
h = min(i.size[1] for i in imgs)
w = min(i.size[0] for i in imgs)


def grab(img):
    ch = len(img.pixels[:]) // (img.size[1] * img.size[0])
    a = np.array(img.pixels[:], dtype=np.float32).reshape(
        img.size[1], img.size[0], ch)[::-1]
    return a[:h, :w, :3]


a, b = grab(imgs[0]), grab(imgs[1])
for i in imgs:
    bpy.data.images.remove(i)
d = np.abs(a - b).mean(axis=2)
print("diff %s vs %s  mean %.4f  p95 %.4f  moved%% %.1f" %
      (os.path.basename(a_path), os.path.basename(b_path), d.mean(),
       np.percentile(d, 95), 100 * (d > 0.02).mean()))
for name, sl in (("top", slice(0, h // 3)), ("mid", slice(h // 3, 2 * h // 3)),
                 ("bottom", slice(2 * h // 3, h))):
    print("   %-6s mean %.4f  moved%% %.1f" %
          (name, d[sl].mean(), 100 * (d[sl] > 0.02).mean()))
