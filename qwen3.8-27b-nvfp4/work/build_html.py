#!/usr/bin/env python3
"""Assemble the offline single-file index.html viewer.

Inlines:
  - Three.js core + GLTFLoader + OrbitControls + PointerLockControls (local UMD)
  - garden.glb as a base64 payload (window.__GLB_B64__)
into work/index_template.html -> index.html
"""
import base64
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(HERE, "work")


def read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def wrap_js(path, guard):
    code = read(path)
    # Neutralize any strict-mode collisions from concatenated UMD files by
    # wrapping each in an IIFE so their top-level vars don't leak/collide.
    return f"<script>\n/* ---- {guard} (inlined, local) ---- */\n(function(){{\n{code}\n}})();\n</script>"


def main():
    tpl = read(os.path.join(WORK, "index_template.html"))

    three_core = wrap_js(
        os.path.join(WORK, "um_three@0.147.0_build_three.min.js"), "three.min.js r147"
    )
    gltf = wrap_js(
        os.path.join(WORK, "um_three@0.147.0_examples_js_loaders_GLTFLoader.js"),
        "GLTFLoader.js",
    )
    orbit = wrap_js(
        os.path.join(WORK, "um_three@0.147.0_examples_js_controls_OrbitControls.js"),
        "OrbitControls.js",
    )
    plc = wrap_js(
        os.path.join(WORK, "um_three@0.147.0_examples_js_controls_PointerLockControls.js"),
        "PointerLockControls.js",
    )

    with open(os.path.join(HERE, "garden.glb"), "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")

    glb_script = f'<script>window.__GLB_B64__ = "{b64}";</script>\n'

    out = (
        tpl.replace("__THREE_CORE__", three_core)
        .replace("__THREE_GLTF__", gltf)
        .replace("__THREE_ORBIT__", orbit)
        .replace("__THREE_POINTERLOCK__", plc)
        .replace("__GLB_DATA__", glb_script)
    )

    leftover = [t for t in ("__THREE_CORE__", "__THREE_GLTF__", "__THREE_ORBIT__",
                            "__THREE_POINTERLOCK__", "__GLB_DATA__") if t in out]
    if leftover:
        raise SystemExit(f"unreplaced placeholders: {leftover}")

    dst = os.path.join(HERE, "index.html")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(out)

    mb = os.path.getsize(dst) / (1024 * 1024)
    print(f"wrote {dst} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
