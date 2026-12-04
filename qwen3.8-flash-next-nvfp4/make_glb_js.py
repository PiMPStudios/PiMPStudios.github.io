"""Wrap garden.glb in a classic script so index.html works from file://.

Browsers refuse fetch() of a local file, which would otherwise force you to run
a web server just to look at your own garden. A plain <script> tag is exempt, so
the model rides along as base64.

    python3 make_glb_js.py            # writes garden_data.js next to garden.glb
"""
import base64
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(ROOT, 'garden.glb')
dst = os.path.join(ROOT, 'garden_data.js')

if not os.path.exists(src):
    sys.exit('garden.glb not found - run the Blender build first.')

with open(src, 'rb') as fh:
    raw = fh.read()
b64 = base64.b64encode(raw).decode('ascii')

with open(dst, 'w', encoding='utf-8') as fh:
    fh.write('/* garden.glb, base64. Regenerate with: python3 make_glb_js.py */\n')
    fh.write('window.GARDEN_GLB_B64 = "')
    step = 16384
    for i in range(0, len(b64), step):
        fh.write(b64[i:i + step])
        if (i // step) % 32 == 31:
            fh.write('\\\n')
    fh.write('";\n')

print('garden.glb   %.1f MB' % (len(raw) / 1e6))
print('garden_data.js %.1f MB' % (os.path.getsize(dst) / 1e6))
