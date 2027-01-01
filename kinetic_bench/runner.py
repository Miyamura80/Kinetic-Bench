"""Runs an ACP agent on one task.

The bench is the ACP client. It launches the agent CLI, which brings its own login
(for example a Claude or ChatGPT subscription), and hands it the robot as an MCP
server. API keys are removed from the agent's environment unless asked otherwise,
so a run cannot silently bill an API account.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import multiprocessing
import os
import shlex
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import acp
from acp.schema import (AllowedOutcome, ClientCapabilities, DeniedOutcome, HttpMcpServer, Implementation,
                        RequestPermissionResponse, TextContentBlock)

from .env import Env, SimulationDiverged
from .mcp_server import SERVER_NAME, ToolServer
from .photos import attach
from .tasks import TASKS

API_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


@dataclass
class AgentSpec:
    command: str
    meta: dict = field(default_factory=dict)  # session/new _meta
    locked: bool = False  # True if the options above remove the agent's own tools
    skills: bool = False  # True if --skills works with this agent


AGENTS = {
    # tools=[] removes shell, file and web tools; only the robot is left.  "summarized" logs summaries of the reasoning.
    "claude": AgentSpec("npx -y @agentclientprotocol/claude-agent-acp@0.120.1",
                        {"claudeCode": {"options": {"tools": [], "settingSources": [], "strictMcpConfig": True,
                                                     "thinking": {"type": "adaptive", "display": "summarized"}}}}, True, True),
    "codex": AgentSpec("npx -y @agentclientprotocol/codex-acp@2.18.0"),
    "gemini": AgentSpec("npx -y @google/gemini-cli@0.74.1 --acp"),
}

PROMPT = """You control a robot in a physics simulation: {robot}. Use only the tools of the "{server}" MCP server. Do not use a \
shell, files, the web or any other tool; doing so voids the run.

TASK: {instruction}

Good to know:
- Coordinates: x points east, y points north, headings are in degrees counter-clockwise from east (90 is north). Every tool result \
reports your pose.
- Every action returns a new camera image. Use look to aim the camera and measure_point to turn a pixel into a 3D position.
- The simulation is paused while you think. You have {calls} tool calls.
- Collisions lower the score. Hitting people or vehicles, or breaking a stated safety rule, scores zero.
- Work autonomously; nobody will answer questions. Call finish when you are done."""


SKILLS_NOTE = """
- You also have skills. The Skill tool, which loads them, is allowed: {names}."""


def load_skills(folder) -> dict[str, Path]:
    """Skill name -> its folder, for a folder that holds <name>/SKILL.md."""
    if not folder:
        return {}
    found = {f.parent.name: f.parent for f in sorted(Path(folder).expanduser().glob("*/SKILL.md"))}
    if not found:
        raise ValueError(f"no <name>/SKILL.md in {folder}")
    return found


def skills_digest(skills: dict[str, Path]) -> str:
    """Changes when any skill changes, so that results with different skills are not mixed up."""
    h = hashlib.sha256()
    for name, d in skills.items():
        h.update(name.encode() + b"\0" + (d / "SKILL.md").read_bytes() + b"\0")
    return h.hexdigest()[:12]


class BenchClient(acp.Client):
    def __init__(self, log_path: Path, skills=()):
        self.log_path, self.foreign, self.usage = log_path, set(), None
        self.skills, self.skills_used, self.text = set(skills), set(), ""
        self.names: dict[str, str] = {}

    def log(self, kind, payload):
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "kind": kind, "data": payload}, default=str) + "\n")

    @staticmethod
    def is_robot(call) -> bool:
        meta = getattr(call, "field_meta", None) or {}
        name = str((meta.get("claudeCode") or {}).get("toolName") or "")
        title = str(getattr(call, "title", None) or "")
        return any(s.startswith((f"mcp__{SERVER_NAME}__", f"{SERVER_NAME}.", f"{SERVER_NAME}/", f"{SERVER_NAME}__")) or
                   f"({SERVER_NAME} MCP" in s or f"mcp.{SERVER_NAME}." in s for s in (name, title))

    def is_skill(self, call) -> bool:
        meta = getattr(call, "field_meta", None) or {}
        return bool(self.skills) and (meta.get("claudeCode") or {}).get("toolName") == "Skill"

    def note_skill(self, call):
        name = (getattr(call, "raw_input", None) or {}).get("skill")
        if name in self.skills:
            self.skills_used.add(name)
        elif name:
            self.foreign.add(f"skill {name}")

    async def session_update(self, session_id, update, **kw):
        kind = getattr(update, "session_update", type(update).__name__)
        if kind not in ("available_commands_update",):
            data = update.model_dump(mode="json", by_alias=True, exclude_none=True, exclude={"raw_output", "content"}
                                     if kind.startswith("tool_call") else None)
            ((data.get("_meta") or {}).get("claudeCode") or {}).pop("toolResponse", None)  # repeats trace.jsonl and the frames
            self.log(kind, data)
        if kind in ("tool_call", "tool_call_update") and self.is_skill(update):
            self.note_skill(update)
        elif kind == "tool_call" and not self.is_robot(update):
            self.foreign.add(update.title or update.tool_call_id)
        if kind == "agent_message_chunk":
            self.text += getattr(update.content, "text", "")
        if kind == "tool_call" and self.text and not self.text.endswith("\n"):
            self.text += "\n"
        if kind == "usage_update":
            self.usage = update.model_dump(mode="json", by_alias=True, exclude_none=True)

    async def request_permission(self, session_id, tool_call, options, **kw):
        ok = self.is_robot(tool_call) or (self.is_skill(tool_call) and (tool_call.raw_input or {}).get("skill") in self.skills)
        want = ("allow_once", "allow_always") if ok else ("reject_once", "reject_always")
        pick = next((o for k in want for o in options if o.kind == k), None)
        self.log("permission", {"tool": tool_call.title, "allowed": ok})
        if pick is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=pick.option_id))


async def _drive(env: Env, server: ToolServer, spec: AgentSpec, client: BenchClient, model, timeout, use_api_key,
                 skills: dict[str, Path]):
    environ = {k: v for k, v in os.environ.items() if use_api_key or k not in API_KEYS}
    cmd = shlex.split(spec.command)
    with tempfile.TemporaryDirectory(prefix="kinetic-agent-") as cwd:  # empty: nothing to read or edit
        for name, src in skills.items():
            shutil.copytree(src, Path(cwd) / ".claude/skills" / name)
        async with acp.spawn_agent_process(client, cmd[0], *cmd[1:], env=environ, cwd=cwd,
                                           transport_kwargs={"limit": 64 * 2**20}) as (conn, proc):
            init = await asyncio.wait_for(conn.initialize(acp.PROTOCOL_VERSION, ClientCapabilities(),
                                                          Implementation(name="kinetic-bench", version="0.1.0")), 180)
            caps = init.agent_capabilities and init.agent_capabilities.mcp_capabilities
            if not (caps and caps.http):
                raise RuntimeError("this ACP agent does not support HTTP MCP servers, which the robot tools need")
            meta = json.loads(json.dumps(spec.meta))
            if skills:  # the workspace holds nothing but these skills, so loading project settings adds nothing else
                meta["claudeCode"]["options"].update(tools=["Skill"], settingSources=["project"], skills=list(skills))
            if model and "claudeCode" in meta:
                meta["claudeCode"]["options"]["model"] = model
            session = await asyncio.wait_for(conn.new_session(
                cwd=cwd, mcp_servers=[HttpMcpServer(name=SERVER_NAME, url=server.url, headers=[])], **meta), 180)
            if model and "claudeCode" not in meta:
                await conn.set_config_option(config_id="model", session_id=session.session_id, value=model)
            t = env.task
            text = PROMPT.format(robot=env.robot.label, server=SERVER_NAME, instruction=t.instruction, calls=t.max_calls)
            if skills:
                text += SKILLS_NOTE.format(names=", ".join(skills))
            turn = asyncio.create_task(conn.prompt(session.session_id, [TextContentBlock(type="text", text=text)]))
            over = asyncio.create_task(server.done.wait())
            try:
                await asyncio.wait({turn, over}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if over.done() and not turn.done():  # let it say goodbye, then stop it
                    await asyncio.wait({turn}, timeout=30)
                if not turn.done():
                    if not over.done():
                        env.end("wall-clock timeout")
                    await conn.cancel(session.session_id)
                    await asyncio.wait({turn}, timeout=20)
                reply = turn.result() if turn.done() else None
            finally:
                over.cancel()
                turn.cancel()
            info = init.agent_info
            return {"agent_info": info and {"name": info.name, "version": info.version},
                    "stop_reason": reply and reply.stop_reason}


async def run_episode(agent: str, task_id: str, seed: int, out: Path, model=None, timeout=1800, use_api_key=False,
                      skills=None, sign=None) -> dict:
    """`agent` is a key of AGENTS or a full command line for any other ACP agent.

    Each episode gets its own process: Filament allows one context per process and ties it to one thread, and it aborts
    the process on errors, which must not take the other episodes down.
    """
    if load_skills(skills) and not (AGENTS.get(agent) and AGENTS[agent].skills):
        raise ValueError(f"skills are not supported for agent {agent!r} yet, only for: "
                         + ", ".join(k for k, v in AGENTS.items() if v.skills))
    run_dir = Path(out) / f"{task_id}-s{seed}"
    if (run_dir / "result.json").exists():
        raise FileExistsError(f"{run_dir} already holds a result; choose another --out")
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("trace.jsonl", "acp.jsonl"):
        (run_dir / stale).unlink(missing_ok=True)
    child = multiprocessing.get_context("spawn").Process(
        target=_child, args=(agent, task_id, seed, run_dir, model, timeout, use_api_key, skills, sign))
    child.start()
    try:
        while child.is_alive():
            await asyncio.sleep(0.1)
    finally:
        if child.is_alive():
            child.terminate()
        child.join()
    if not (run_dir / "result.json").exists():
        crash = dict(task=task_id, seed=seed, success=False, score=None, goals={}, violations={}, answer=None,
                     end_reason="crash", tool_calls=0, agent=agent, model=model, valid=False,
                     void_reason=f"episode process died with exit code {child.exitcode}")
        (run_dir / "result.json").write_text(json.dumps(crash, indent=2))
    return json.loads((run_dir / "result.json").read_text())


def _child(*args):
    asyncio.run(_episode(*args))


async def _episode(agent, task_id, seed, run_dir: Path, model, timeout, use_api_key, skills, sign):
    spec, skills = AGENTS.get(agent) or AgentSpec(agent), load_skills(skills)
    pool, t0, extra, error = ThreadPoolExecutor(1), time.time(), {}, None
    loop, client = asyncio.get_running_loop(), BenchClient(run_dir / "acp.jsonl", skills)
    try:
        env = await loop.run_in_executor(pool, lambda: Env(TASKS[task_id](), seed, run_dir, sign=sign))
        photos = await loop.run_in_executor(pool, lambda: attach(env, run_dir))
        async with ToolServer(env, pool) as server:
            try:
                extra = await _drive(env, server, spec, client, model, timeout, use_api_key, skills)
            except Exception as e:
                error = e
            error = server.error or error
        if photos:
            await loop.run_in_executor(pool, lambda: photos.shoot("end"))
        result = await loop.run_in_executor(pool, env.result)
    finally:
        pool.shutdown(wait=True)
    void = None
    if error is not None:
        void = f"{type(error).__name__}: {error}"
        if isinstance(error, SimulationDiverged):
            void = "simulation diverged: " + str(error)
    elif client.foreign:
        void = "agent used tools other than the robot: " + ", ".join(sorted(client.foreign))
    result.update(agent=agent, model=model, valid=void is None, void_reason=void, own_tools_disabled=spec.locked,
                  skills=list(skills), skills_digest=skills_digest(skills) if skills else None,
                  skills_used=sorted(client.skills_used), agent_text=client.text, usage=client.usage, wall_seconds=round(time.time() - t0, 1),
                  finished_at=round(time.time()), **extra)
    if void:
        result.update(success=False, score=None)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
