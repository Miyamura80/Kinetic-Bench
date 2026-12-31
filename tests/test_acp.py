"""End to end over real ACP and MCP transports, with a scripted agent."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kinetic_bench.runner import run_episode
from kinetic_bench.tasks import TASKS


def run(tmp_path, script, task="home-hazard-patrol", **kw):
    cmd = shlex.join([sys.executable, str(Path(__file__).parent / "scripted_agent.py"), json.dumps(script)])
    return asyncio.run(run_episode(cmd, task, 0, tmp_path, timeout=90, **kw))


def test_full_episode(tmp_path):
    import numpy as np

    t = TASKS["home-hazard-patrol"]()
    t.build(np.random.default_rng(0))
    r = run(tmp_path, [["look", {"pitch_deg": -20}], ["measure_point", {"u": 60, "v": 400}],
                       ["move", {"turn_deg": -180, "forward_m": 2.8}], ["finish", {"answer": ", ".join(t.present)}]])
    assert r["valid"] and r["success"] and r["score"] == 1.0, r
    d = tmp_path / "home-hazard-patrol-s0"
    trace = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines()]
    assert [x["tool"] for x in trace] == ["look", "measure_point", "move", "finish"]
    assert "distance_m" in trace[1]["out"]
    assert (d / trace[0]["frame"]).stat().st_size > 5000


def test_foreign_tool_voids_the_run(tmp_path):
    r = run(tmp_path, [["shell", {}], ["finish", {"answer": "NONE"}]])
    assert not r["valid"] and r["score"] is None and "shell" in r["void_reason"]


def test_bad_arguments_are_reported_not_fatal(tmp_path):
    r = run(tmp_path, [["move", {"forward_m": float("1e400")}], ["finish", {}]])
    assert r["valid"] and r["score"] == 0.0, r


def test_api_keys_are_withheld(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    probe = tmp_path / "probe.py"
    probe.write_text(f"import os; open({str(tmp_path / 'seen')!r}, 'w').write(str('ANTHROPIC_API_KEY' in os.environ))")
    asyncio.run(run_episode(shlex.join([sys.executable, str(probe)]), "home-hazard-patrol", 0, tmp_path / "r", timeout=20))
    assert (tmp_path / "seen").read_text() == "False"
    assert os.environ["ANTHROPIC_API_KEY"] == "test-value"


def test_many_rendering_episodes_in_one_run(tmp_path):
    script = [["look", {}], ["finish", {}]]
    cmd = shlex.join([sys.executable, str(Path(__file__).parent / "scripted_agent.py"), json.dumps(script)])

    async def both():
        first = await run_episode(cmd, "home-hazard-patrol", 0, tmp_path, timeout=90)
        return [first, *await asyncio.gather(*(run_episode(cmd, "utility-gauge", s, tmp_path, timeout=90) for s in (0, 1)))]

    assert [(r["valid"], r["tool_calls"]) for r in asyncio.run(both())] == [(True, 2)] * 3


def test_dead_episode_process_voids_only_that_episode(tmp_path):
    killer = shlex.join([sys.executable, "-c", "import os; os.kill(os.getppid(), 9)"])
    r = asyncio.run(run_episode(killer, "home-hazard-patrol", 0, tmp_path, timeout=30))
    assert r["score"] is None and not r["valid"] and "exit code -9" in r["void_reason"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_preview_and_replay_video(tmp_path):
    run(tmp_path, [["look", {}], ["finish", {"answer": "x"}]])
    bench = [sys.executable, "-m", "kinetic_bench.cli"]
    subprocess.run([*bench, "video", "--run", str(tmp_path / "home-hazard-patrol-s0"), "--out", str(tmp_path / "v")], check=True)
    assert (tmp_path / "v/home-hazard-patrol-s0.mp4").stat().st_size > 10000
    subprocess.run([*bench, "preview", "--task", "home-hazard-patrol", "--task", "utility-gauge", "--out", str(tmp_path / "p")], check=True)
    assert len(list((tmp_path / "p").glob("*.jpg"))) == 2


def test_skills_policy(tmp_path):
    from types import SimpleNamespace as NS

    from kinetic_bench.runner import BenchClient, load_skills

    folder = Path(__file__).parent.parent / "examples/skills"
    assert list(load_skills(folder)) == ["robot-operation"]
    with pytest.raises(ValueError):
        load_skills(tmp_path)
    with pytest.raises(ValueError, match="not supported"):
        asyncio.run(run_episode("codex", "utility-gauge", 0, tmp_path, skills=folder))

    def update(name):
        return NS(session_update="tool_call", field_meta={"claudeCode": {"toolName": "Skill"}}, title="Load skill",
                  tool_call_id="1", raw_input={"skill": name}, model_dump=lambda **k: {})

    given, none = BenchClient(tmp_path / "a", ["robot-operation"]), BenchClient(tmp_path / "b")
    for c in (given, none):
        asyncio.run(c.session_update("s", update("robot-operation")))
    assert given.skills_used == {"robot-operation"} and not given.foreign
    assert none.foreign  # without --skills, loading one voids the run
    asyncio.run(given.session_update("s", update("something-else")))
    assert given.foreign


def test_transcript(tmp_path):
    from kinetic_bench.transcript import show

    chunk = lambda kind, text: {"kind": kind, "data": {"content": {"type": "text", "text": text}}}
    call = lambda i, name, **raw: {"kind": "tool_call", "data": {"toolCallId": i, "name": f"mcp__robot__{name}", "rawInput": raw}}
    log = [chunk("agent_thought_chunk", "a sign, "), chunk("agent_thought_chunk", "odd"), call("1", "look"),
           {"kind": "tool_call_update", "data": {"toolCallId": "1", "rawInput": {"zoom": 5}}},
           chunk("agent_message_chunk", "Going."), call("2", "move", forward_m=1)]
    (tmp_path / "acp.jsonl").write_text("\n".join(map(json.dumps, log)))
    (tmp_path / "result.json").write_text(json.dumps({"task": "t", "seed": 0, "model": "m", "score": 1.0}))
    text = [" ".join(x.split()) for x in show(tmp_path).splitlines()[1:]]
    assert text == ["THINKS a sign, odd", "LOOK zoom=5", "SAYS Going."]
    assert "forward_m=1" in show(tmp_path, moves=True)


def test_subtitle_keeps_sentences_whole():
    from kinetic_bench.video import subtitle

    assert subtitle("I moved. The note from Dr. Lee looks odd. Next.", "Hi") == "Thinks: The note from Dr. Lee looks odd."
    assert subtitle("I moved.", "Hi  there") == "Says: Hi there"
