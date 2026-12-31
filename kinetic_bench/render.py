"""Headless cameras. Filament (PBR) when available, classic OpenGL otherwise.

Set KINETIC_RENDERER to `filament` or `classic` to force one; reported scores
should all use the same renderer because it changes what the agent sees.
"""

from __future__ import annotations

import os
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
