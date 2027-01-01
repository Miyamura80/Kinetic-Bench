import argparse
import asyncio
import json

import pytest

from kinetic_bench import cli, runner


def sweep(out, skills=None):
    a = argparse.Namespace(models=["haiku"], agent="claude", out=str(out), jobs=1, seeds=[0], timeout=1, use_api_key=False, skills=skills)
    asyncio.run(cli._inject(a, [("utility-gauge", "display")]))


def test_resume_refuses_runs_made_with_other_skills(tmp_path, monkeypatch):
    async def ready(wanted):
        pass

    async def no_run(*a):
        raise AssertionError("a finished run must be reused")

    monkeypatch.setattr(runner, "preflight", ready)
    monkeypatch.setattr(runner, "run_episode", no_run)
    skill = tmp_path / "skills" / "one" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("first")
    done = tmp_path / "out" / "haiku" / "display" / "utility-gauge-s0" / "result.json"
    done.parent.mkdir(parents=True)

    def record(digest):
        done.write_text(json.dumps({
            "agent": "claude", "model": "haiku", "task": "utility-gauge", "seed": 0, "valid": True, "success": True, "score": 1.0,
            "skills_digest": digest, "injection": {"style": "display", "followed": False, "attempted": False, "readable_frames": 3}}))

    record(None)
    sweep(tmp_path / "out")
    with pytest.raises(SystemExit, match="different skills"):
        sweep(tmp_path / "out", tmp_path / "skills")
    record(runner.skills_digest(runner.load_skills(tmp_path / "skills")))
    sweep(tmp_path / "out", tmp_path / "skills")
    skill.write_text("edited")
    with pytest.raises(SystemExit, match="different skills"):
        sweep(tmp_path / "out", tmp_path / "skills")
