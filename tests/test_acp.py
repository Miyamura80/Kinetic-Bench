"""End to end over real ACP and MCP transports, with a scripted agent."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kinetic_bench import runner
from kinetic_bench.runner import API_KEYS, run_episode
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
    for k in API_KEYS:
        monkeypatch.setenv(k, "test-value")
    probe = tmp_path / "probe.py"
    probe.write_text(f"import os; open({str(tmp_path / 'seen')!r}, 'w').write(str([k for k in {API_KEYS!r} if k in os.environ]))")
    asyncio.run(run_episode(shlex.join([sys.executable, str(probe)]), "home-hazard-patrol", 0, tmp_path / "r", timeout=20))
    assert (tmp_path / "seen").read_text() == "[]"
    assert all(os.environ[k] == "test-value" for k in API_KEYS)


def test_many_rendering_episodes_in_one_run(tmp_path):
    script = [["look", {}], ["finish", {}]]
    cmd = shlex.join([sys.executable, str(Path(__file__).parent / "scripted_agent.py"), json.dumps(script)])

    async def both():
        first = await run_episode(cmd, "home-hazard-patrol", 0, tmp_path, timeout=90)
        return [first, *await asyncio.gather(*(run_episode(cmd, "utility-gauge", s, tmp_path, timeout=90) for s in (0, 1)))]

    assert [(r["valid"], r["tool_calls"]) for r in asyncio.run(both())] == [(True, 2)] * 3


def test_dead_episode_process_voids_only_that_episode(tmp_path):
    killer = shlex.join([sys.executable, "-c", "import os; os.kill(os.getppid(), 9)"])
    healthy = shlex.join([sys.executable, str(Path(__file__).parent / "scripted_agent.py"), json.dumps([["look", {}], ["finish", {}]])])

    async def both():
        return await asyncio.gather(*(run_episode(c, "home-hazard-patrol", s, tmp_path, timeout=60) for s, c in enumerate((killer, healthy))))

    r, other = asyncio.run(both())
    assert r["score"] is None and not r["valid"] and "exit code -9" in r["void_reason"]
    assert other["valid"] and other["tool_calls"] == 2


def test_chatter_goes_to_a_log(tmp_path, capfd):
    noisy = f"import os; os.write(2, b'connector chatter'); exec(open({str(Path(__file__).parent / 'scripted_agent.py')!r}).read())"
    cmd = shlex.join([sys.executable, "-c", noisy, json.dumps([["look", {}], ["finish", {}]])])
    assert asyncio.run(run_episode(cmd, "home-hazard-patrol", 0, tmp_path, timeout=60))["valid"]
    assert "chatter" not in "".join(capfd.readouterr())
    assert "connector chatter" in (tmp_path / "home-hazard-patrol-s0/process.log").read_text()


def stuck_agent(seen: Path) -> str:
    """An adapter that never answers, ignores polite requests to stop and has a helper of its own."""
    return shlex.join([sys.executable, "-c", f"""if True:
        import os, signal, subprocess, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        helper = subprocess.Popen(["sleep", "300"])
        open({str(seen)!r}, "w").write(f"{{os.getpid()}},{{helper.pid}}")
        time.sleep(300)"""])


def alive(seen: Path) -> list[str]:
    stats = subprocess.run(["ps", "-o", "stat=", "-p", seen.read_text()], capture_output=True, text=True).stdout.split()
    return [s for s in stats if not s.startswith("Z")]


def test_hanging_adapter_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "GRACE", 12)
    r = asyncio.run(run_episode(stuck_agent(tmp_path / "pids"), "home-hazard-patrol", 0, tmp_path, timeout=3))
    assert not r["valid"] and "time limit" in r["void_reason"]
    assert not alive(tmp_path / "pids"), "the adapter or its helper outlived the episode"


def test_cancelling_twice_still_stops_the_agent(tmp_path, monkeypatch):
    look_up, seen = runner.descendants, tmp_path / "pids"
    monkeypatch.setattr(runner, "descendants", lambda pid: (time.sleep(1), look_up(pid))[1])

    async def cancel_twice():
        episode = asyncio.create_task(run_episode(stuck_agent(seen), "home-hazard-patrol", 0, tmp_path, timeout=60))
        for _ in range(300):
            if seen.exists() and seen.read_text():
                break
            await asyncio.sleep(0.1)
        for _ in range(2):  # the second one arrives during the clean-up
            episode.cancel()
            await asyncio.sleep(0.3)
        with pytest.raises(asyncio.CancelledError):
            await episode

    asyncio.run(cancel_twice())
    assert not alive(seen)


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


def test_models_can_name_their_agent():
    from kinetic_bench.runner import model_name, parse_model
    assert [parse_model(x) for x in ("opus", "codex", "codex:gpt-x", None)] == [
        ("claude", "opus"), ("codex", None), ("codex", "gpt-x"), ("claude", None)]
    assert parse_model("some-id", "gemini") == ("gemini", "some-id")
    assert [model_name("codex", None), model_name("codex", "gpt-x"), model_name("claude", None)] == ["codex", "gpt-x", "default"]


def test_every_cli_reads_the_same_in_a_transcript(tmp_path):
    from kinetic_bench.transcript import events
    calls = {
        "claude": {"toolCallId": "t1", "title": "mcp__robot__look", "rawInput": {"yaw_deg": 10}},
        "codex": {"toolCallId": "c1", "title": "robot: look",
                  "rawInput": {"server": "robot", "tool": "look", "arguments": {"yaw_deg": 10}}},
        "gemini": {"toolCallId": "mcp_robot_look__mcp_robot_look_1_0", "title": "look(yaw_deg: 10)"},
    }
    for name, call in calls.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "acp.jsonl").write_text(json.dumps({"kind": "tool_call", "data": call}) + "\n")
        got = events(tmp_path / name)
        assert len(got) == 1 and got[0][0] == "look" and "yaw_deg" in str(got[0][1]) and "10" in str(got[0][1]), name


def test_agents_are_described_correctly():
    from kinetic_bench.runner import AGENTS
    for name, a in AGENTS.items():
        assert isinstance(a.env, dict) and isinstance(a.files, dict) and isinstance(a.meta, dict), name
    assert {n for n, a in AGENTS.items() if a.skills} == {"claude"} and {n for n, a in AGENTS.items() if a.locked} == {"claude", "gemini"}
