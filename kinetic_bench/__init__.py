"""Kinetic-Bench: AI agents driving simulated robots over ACP."""

import os
import sys

if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")  # no screen; must be set before MuJoCo is imported
