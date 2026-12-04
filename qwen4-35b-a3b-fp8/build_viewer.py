#!/usr/bin/env python3
"""Bundle three.js (ES modules) + addons + embedded GLB into a single
file://-safe index.html (classic scripts, no server, no CORS)."""
import base64
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, 'vendor')
OUT = os.path.join(HERE, 'index.html')
GLB = os.path.join(HERE, 'garden.glb')
TEMPLATE = os.path.join(HERE, 'viewer_template.html')


def read(p):
    with open(p, 'r', encoding='utf-8') as f:
        return f.read()


def wrap_iife(body, ret_names, header=''):
    return "(function(){'use strict';%s\n%s\nreturn {%s};\n})()" % (
        header, body, ret_names)


def convert_module(src, three_global='THREE', extra_imports=None):
    """Turn an ES module that imports from 'three' into an IIFE body."""
    # import {...} from 'three';  (multi-line allowed)
    src = re.sub(r"import\s*\{([^}]*)\}\s*from\s*'three'\s*;",
                 lambda m: "const {%s} = %s;" % (m.group(1), three_global),
                 src, count=1, flags=re.S)
    # other relative imports -> handled by caller via extra_imports replacement
    if extra_imports:
        for pat, rep in extra_imports:
            src = re.sub(pat, rep, src, count=1, flags=re.S)
    # inline `export function` -> `function`
    src = re.sub(r"^export\s+function\s", "function ", src, flags=re.M)
    src = re.sub(r"^export\s+class\s", "class ", src, flags=re.M)
    src = re.sub(r"^export\s+const\s", "const ", src, flags=re.M)
    # trailing `export { ... };` -> capture names
    m = re.search(r"export\s*\{([^}]*)\}\s*;?\s*$", src, flags=re.S)
    ret = ''
    if m:
        ret = m.group(1)
        src = src[:m.start()]
    return src, ret


def main():
    three_src = read(os.path.join(VENDOR, 'three.module.js'))
    bgu_src = read(os.path.join(VENDOR, 'BufferGeometryUtils.js'))
    gltf_src = read(os.path.join(VENDOR, 'GLTFLoader.js'))
    orbit_src = read(os.path.join(VENDOR, 'OrbitControls.js'))

    # --- three core: single trailing export -> return {...}
    m = re.search(r"\nexport\s*\{([^}]*)\}\s*;?\s*$", three_src, flags=re.S)
    three_ret = m.group(1)
    three_body = three_src[:m.start()]
    three_js = "var THREE = (function(){'use strict';\n%s\nreturn {%s};\n})();" % (
        three_body, three_ret)

    # --- BufferGeometryUtils: needs THREE, returns toTrianglesDrawMode etc.
    bgu_body, bgu_ret = convert_module(bgu_src)
    bgu_js = "var __BGU__ = (function(){'use strict';\n%s\nreturn {%s};\n})();" % (
        bgu_body, bgu_ret)

    # --- GLTFLoader: needs THREE + toTrianglesDrawMode from BGU
    gltf_body, gltf_ret = convert_module(
        gltf_src,
        extra_imports=[(r"import\s*\{\s*toTrianglesDrawMode\s*\}\s*from\s*'[^']*';",
                        "const { toTrianglesDrawMode } = __BGU__;")])
    gltf_js = "var __GLTF__ = (function(){'use strict';\n%s\nreturn {%s};\n})();" % (
        gltf_body, gltf_ret)

    # --- OrbitControls: needs THREE
    orbit_body, orbit_ret = convert_module(orbit_src)
    orbit_js = "var __ORBIT__ = (function(){'use strict';\n%s\nreturn {%s};\n})();" % (
        orbit_body, orbit_ret)

    bundle = "\n".join([
        three_js,
        bgu_js,
        gltf_js,
        orbit_js,
        "THREE.GLTFLoader = __GLTF__.GLTFLoader;",
        "THREE.OrbitControls = __ORBIT__.OrbitControls;",
        "THREE.BufferGeometryUtils = __BGU__;",
    ])

    with open(GLB, 'rb') as f:
        glb_b64 = base64.b64encode(f.read()).decode('ascii')

    tpl = read(TEMPLATE)
    html = tpl.replace('/*__THREE_BUNDLE__*/', bundle)
    html = html.replace('/*__GLB_B64__*/', glb_b64)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(html)
    print('wrote %s (%.1f MB)' % (OUT, os.path.getsize(OUT) / 1e6))


if __name__ == '__main__':
    main()