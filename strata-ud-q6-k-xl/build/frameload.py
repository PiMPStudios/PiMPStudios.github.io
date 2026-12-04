#!/usr/bin/env python3
"""Frame load: how much of each camera frame the plants would cover.

Reads the plant list that generate_garden.py prints with GG_DEBUG=1 and
estimates each canopy's screen fraction from its distance and radius.
Anything over ~100% means a closed canopy standing in front of the picture.

    GG_DEBUG=1 blender --background --python generate_garden.py -- --no-render \\
        | grep '^PLANT' > /tmp/pl.txt
    python3 build/frameload.py /tmp/pl.txt hero
"""
import math
import sys

sys.path.insert(0, ".")
from gen import layout as L  # noqa: E402

R_FN = {
    "sakura": lambda s: 0.47 * 8.4 * s + 1.0,
    "maple": lambda s: 0.40 * 5.6 * s + 0.8,
    "pine": lambda s: 2.6 * s + 0.6,
    "shrub": lambda s: 1.1 * s + 0.4,
}
H_FN = {
    "sakura": lambda s: 0.72 * 8.4 * s,
    "maple": lambda s: 0.74 * 5.6 * s,
    "pine": lambda s: 0.8 * 6.6 * s,
    "shrub": lambda s: 1.2 * s,
}


def main(path, key):
    loc, tgt, lens, _r = L.CAMERAS[key]
    ax = math.atan2(tgt[1] - loc[1], tgt[0] - loc[0])
    ae = math.atan2(tgt[2] - loc[2], math.hypot(tgt[0] - loc[0], tgt[1] - loc[1]))
    hw = math.atan(18.0 / lens)
    hh = math.atan(10.125 / lens)
    rows, tot = [], 0.0
    for ln in open(path):
        if not ln.startswith("PLANT"):
            continue
        _, k, xs, ys, ss = ln.split()
        x, y, s = float(xs), float(ys), float(ss)
        kind = k.replace("spec-", "")
        if kind not in R_FN:
            continue
        R, H = R_FN[kind](s), H_FN[kind](s)
        hd = math.hypot(x - loc[0], y - loc[1])
        if hd < 1.0:
            continue
        ang = abs((math.atan2(y - loc[1], x - loc[0]) - ax + math.pi)
                  % (2 * math.pi) - math.pi)
        e0 = math.atan2(H - R * 0.5 - loc[2], hd)
        e1 = math.atan2(H + R * 0.5 - loc[2], hd)
        aw = math.atan2(R, max(hd - R, 1.5))
        vis_w = max(0.0, min(ang + aw, hw) - max(ang - aw, 0.0))
        vis_h = max(0.0, min(e1, ae + hh) - max(e0, ae - hh))
        frac = (vis_w * vis_h) / (2.0 * hw * 2.0 * hh)
        if frac > 0.002:
            tot += frac
            rows.append((frac, math.degrees(ang), hd, k, x, y))
    rows.sort(reverse=True)
    print("frame load for Cam_%s  (lens %g, half-frame %.0f x %.0f deg)"
          % (key.capitalize(), lens, math.degrees(hw), math.degrees(hh)))
    print("%-14s %7s %7s %7s %8s %8s" % ("plant", "share", "off°", "dist", "x", "y"))
    for f, a, d, k, x, y in rows[:16]:
        print("%-14s %6.1f%% %+7.1f %7.1f %8.1f %8.1f" % (k, 100 * f, a, d, x, y))
    print("total canopy load: %.0f%%   (%d plants in frame)"
          % (100 * tot, len(rows)))
    print("aim for under ~90%%: the pagoda, water and sky need room.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/pl.txt",
         sys.argv[2] if len(sys.argv) > 2 else "hero")
