import subprocess

import pytest

from kinetic_bench import render, runner


def test_probe_draws_a_picture():
    name, why = render.probe()
    assert name in ("filament", "classic"), why


def test_probe_ignores_what_filament_prints(monkeypatch):
    """Recorded on a Mac, where these messages follow the answer."""
    noise = "FEngine (64 bits) created at 0x79558c4000 (threading is enabled)\nFEngine resolved backend: OpenGL\nFeature level: 1\n"
    monkeypatch.delenv("KINETIC_RENDERER", raising=False)
    for out in ("\nrenderer=filament\n" + noise, noise + "\nrenderer=filament\n"):
        monkeypatch.setattr(render.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
        assert runner.check_renderer() == "filament"


def test_no_silent_fallback_to_the_plain_renderer(monkeypatch):
    monkeypatch.delenv("KINETIC_RENDERER", raising=False)
    monkeypatch.setattr(render, "probe", lambda: ("classic", "no driver"))
    with pytest.raises(SystemExit, match="KINETIC_RENDERER=classic"):
        runner.check_renderer()
    monkeypatch.setenv("KINETIC_RENDERER", "classic")
    assert runner.check_renderer() == "classic"
    monkeypatch.setattr(render, "probe", lambda: (None, "broken"))
    with pytest.raises(SystemExit, match="broken"):
        runner.check_renderer()
