import pytest

from kinetic_bench import render, runner


def test_probe_draws_a_picture():
    name, why = render.probe()
    assert name in ("filament", "classic"), why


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
