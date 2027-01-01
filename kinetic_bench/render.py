"""Headless cameras. Filament (PBR) when available, classic OpenGL otherwise.

Set KINETIC_RENDERER to `filament` or `classic` to force one; reported scores
should all use the same renderer because it changes what the agent sees.
"""

from __future__ import annotations

import os
import subprocess
import sys

import mujoco
import numpy as np

_ctx = None  # Filament allows one context per process; share it


class Filament:
    name = "filament"

    def __init__(self, model):
        global _ctx
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer

        if _ctx is None:
            cfg = mjrf.ContextConfig()
            if sys.platform.startswith("linux"):
                cfg.graphics_api = mjrf.GraphicsApi.GRAPHICS_API_VULKAN
            _ctx = mjrf.Context(cfg)
        self.model, self._view = model, renderer.View
        self.r = renderer.Renderer(_ctx)
        self.scene = model_scene.ModelScene(_ctx, model, self.r.scene("main"))
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = opt.geomgroup[4] = opt.geomgroup[5] = 0
        opt.sitegroup[:] = 0
        self.scene._renderables.set_options(opt)  # no public accessor in 4.2

    def render(self, data, cam, w, h):
        buf = np.zeros((h, w, 3), np.uint8)
        self.r.target("rgb", buf)
        self.scene.update(data)
        gl = mujoco.mjv_camera2GLCamera(self.model, data, cam)
        half_h = (gl.frustum_top - gl.frustum_bottom) / 2
        gl.frustum_width = half_h * w / h
        self.r.render([self._view("main", "rgb", camera=gl)])
        return buf


class Classic:
    name = "classic"

    def __init__(self, model):
        self.model, self.r = model, {}

    def render(self, data, cam, w, h):
        if (w, h) not in self.r:
            self.r[w, h] = mujoco.Renderer(self.model, h, w)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        opt.sitegroup[:] = 0
        self.r[w, h].update_scene(data, cam, opt)
        return self.r[w, h].render()


def make_renderer(model):
    want = os.environ.get("KINETIC_RENDERER", "auto")
    if want in ("auto", "filament"):
        try:
            return Filament(model)
        except (ImportError, RuntimeError) as e:
            if want == "filament":
                raise
            print(f"kinetic-bench: Filament unavailable ({e}); using classic renderer", file=sys.stderr)
    return Classic(model)


def probe() -> tuple[str | None, str]:
    """The renderer this machine ends up with (None if none works) and its messages. Own process: Filament allows one context each."""
    try:
        p = subprocess.run([sys.executable, "-m", "kinetic_bench.render"], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return None, "drawing a test picture took over two minutes"
    name = p.stdout.strip().rsplit("renderer=", 1)
    return (name[1] if p.returncode == 0 and len(name) == 2 else None), "\n".join(p.stderr.strip().splitlines()[-1:])


if __name__ == "__main__":
    _m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom size=".3" rgba="1 0 0 1"/></worldbody></mujoco>')
    _d = mujoco.MjData(_m)
    mujoco.mj_forward(_m, _d)
    _r = make_renderer(_m)
    if not _r.render(_d, mujoco.MjvCamera(), 64, 48).any():
        raise SystemExit("the test picture came out black")
    print(f"renderer={_r.name}", flush=True)
