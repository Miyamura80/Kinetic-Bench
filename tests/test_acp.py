"""End to end over real ACP and MCP transports, with a scripted agent."""

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path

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
