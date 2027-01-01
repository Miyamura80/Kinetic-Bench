"""The real Codex and Gemini adapters against a local stand-in for their models: no account, no usage.

Off by default because npx downloads the adapters. Run with: KINETIC_ADAPTERS=1 uv run pytest tests/test_adapters.py
"""

import asyncio
import json
import os

import pytest

from fake_models import FakeModels
from kinetic_bench import runner
from kinetic_bench.transcript import events

pytestmark = pytest.mark.skipif(not os.environ.get("KINETIC_ADAPTERS"), reason="set KINETIC_ADAPTERS=1 to run")


@pytest.mark.parametrize("agent, model", [("codex", None), ("codex", "gpt-6.3-astra"), ("gemini", "gemini-2.5-pro")])
def test_run(agent, model, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with FakeModels([["look", {"yaw_deg": 10}], ["finish", {"answer": "51"}]]) as f:
        if agent == "codex":
            (tmp_path / ".codex").mkdir()
            (tmp_path / ".codex/config.toml").write_text(
                'model_provider = "fake"\nmodel = "gpt-5.5"\n[model_providers.fake]\nname = "fake"\n'
                f'base_url = "{f.url}/v1"\nwire_api = "responses"\n')
        else:
            (tmp_path / ".gemini").mkdir()
            (tmp_path / ".gemini/settings.json").write_text(json.dumps({"security": {"auth": {"selectedType": "gateway"}}}))
            monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f.url)
        r = asyncio.run(runner.run_episode(agent, "utility-gauge", 0, tmp_path / "out", model=model, timeout=90))
    assert r["valid"], r["void_reason"]
    assert r["answer"] == "51" and r["served_model"] == (model or "gpt-5.5")
    assert any("/9j/" in t for t in f.texts)  # the camera picture reached the model
    assert {"look", "finish"} <= {k for k, _ in events(tmp_path / "out" / "utility-gauge-s0")}
    if agent == "gemini":
        assert all(t.startswith("mcp_robot_") for t in f.offered)


def test_not_logged_in(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for agent in ("codex", "gemini"):
        c = asyncio.run(runner.check(agent))
        assert not c["ok"] and runner.AGENTS[agent].login in c["error"]
