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
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path

import acp
from acp.schema import (AllowedOutcome, ClientCapabilities, DeniedOutcome, HttpMcpServer, Implementation,
                        RequestPermissionResponse, TextContentBlock)

from .env import Env, SimulationDiverged
from .mcp_server import SERVER_NAME, ToolServer
from .photos import attach
from .tasks import TASKS

GRACE = 180  # seconds for starting the adapter, the last pictures and the goodbye, on top of the episode's time limit
API_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


@dataclass
class AgentSpec:
    command: str
    _: KW_ONLY
    meta: dict = field(default_factory=dict)  # session/new _meta
    env: dict = field(default_factory=dict)  # dicts are passed as JSON
    files: dict = field(default_factory=dict)  # written to the otherwise empty workspace as JSON
    model_flag: str = ""  # command-line option that picks the model; "" means ACP's "model" session option
    login: str = ""  # how to log in
    personal: str = ""  # the user's own instructions, which this CLI always adds to the prompt
    locked: bool = False  # True if the options above remove the agent's own tools
    skills: bool = False  # True if --skills works with this agent


# Gemini CLI's own tools.  Its allow-list setting ("core") would also block the robot.
GEMINI_TOOLS = ["activate_skill", "enter_plan_mode", "glob", "google_web_search", "grep_search", "invoke_agent", "list_background_processes",
                "list_directory", "read_background_output", "read_file", "replace", "run_shell_command", "update_topic", "web_fetch",
                "write_file", "write_todos"]

AGENTS = {
    # tools=[] removes shell, file and web tools; only the robot is left.  "summarized" logs summaries of the reasoning.
    "claude": AgentSpec("npx -y @agentclientprotocol/claude-agent-acp@0.120.1",
                        meta={"claudeCode": {"options": {"tools": [], "settingSources": [], "strictMcpConfig": True,
                                                     "thinking": {"type": "adaptive", "display": "summarized"}}}}, locked=True, skills=True),
    # Codex cannot drop its file-patching tool; the read-only mode makes it ask, and the answer is no.
    "codex": AgentSpec("npx -y @agentclientprotocol/codex-acp@2.18.0", env={
        "INITIAL_AGENT_MODE": "read-only",
        "CODEX_CONFIG": {"web_search": "disabled", "project_doc_max_bytes": 0, "model_reasoning_summary": "auto",
                         "tools": {"view_image": False},
                         "features": {k: False for k in (
                             "shell_tool", "unified_exec", "apps", "plugins", "browser_use", "browser_use_external", "computer_use",
                             "image_generation", "multi_agent", "multi_agent_v2", "hooks", "goals", "sleep_tool", "tool_suggest", "memories")}}},
        login="npx @openai/codex login", personal="~/.codex/AGENTS.md"),
    # Gemini ignores MCP servers in a folder it does not trust; ours holds only these settings.
    "gemini": AgentSpec("npx -y @google/gemini-cli@0.74.1 --acp --allowed-mcp-server-names " + SERVER_NAME,
                        env={"GEMINI_CLI_TRUST_WORKSPACE": "true"}, model_flag="--model", locked=True,
                        login="npx @google/gemini-cli, then /auth and Sign in with Google", personal="~/.gemini/GEMINI.md",
                        files={".gemini/settings.json": {
                            "tools": {"exclude": GEMINI_TOOLS},
                            "skills": {"enabled": False}, "hooksConfig": {"enabled": False}, "experimental": {"enableAgents": False}}}),
}


def parse_model(text: str | None, agent: str = "claude") -> tuple[str, str | None]:
    """"opus" -> the default agent's model; "codex" -> Codex with its default model; "codex:gpt-x" -> that model of Codex."""
    head, colon, rest = (text or "").partition(":")
    if head in AGENTS and (rest or not colon):
        return head, rest or None
    return agent, text


def model_name(agent: str, model: str | None, served: str | None = None) -> str:
    return model or served or (agent if agent in AGENTS and agent != "claude" else "default")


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
        self.robot_calls: set[str] = set()

    def log(self, kind, payload):
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "kind": kind, "data": payload}, default=str) + "\n")

    def is_robot(self, call) -> bool:
        """Each CLI marks calls to our MCP server in its own way. A permission request may only repeat the id of a known call."""
        meta, given = getattr(call, "field_meta", None) or {}, getattr(call, "raw_input", None)
        i = str(getattr(call, "tool_call_id", None) or "")
        if i in self.robot_calls or i.startswith(f"mcp_{SERVER_NAME}_"):  # Gemini puts the tool's full name in the id
            return True
        if meta.get("is_mcp_tool_call") and isinstance(given, dict):  # Codex
            return given.get("server") == SERVER_NAME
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
        elif kind == "tool_call":
            if self.is_robot(update):
                self.robot_calls.add(update.tool_call_id)
            else:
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


@contextlib.asynccontextmanager
async def _session(spec: AgentSpec, client, model, use_api_key=False, url=None, skills: dict[str, Path] | None = None, quiet=False):
    """Start the agent's CLI and open a session. Yields (connection, session, initialize response, model in use if known)."""
    environ = {k: v for k, v in os.environ.items() if use_api_key or k not in API_KEYS}
    environ |= {k: v if isinstance(v, str) else json.dumps(v) for k, v in spec.env.items()}
    cmd = shlex.split(spec.command) + ([spec.model_flag, model] if model and spec.model_flag else [])
    with tempfile.TemporaryDirectory(prefix="kinetic-agent-") as cwd:  # empty but for our own settings
        for name, content in spec.files.items():
            (Path(cwd) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(cwd) / name).write_text(json.dumps(content))
        for name, src in (skills or {}).items():
            shutil.copytree(src, Path(cwd) / ".claude/skills" / name)
        async with acp.spawn_agent_process(client, cmd[0], *cmd[1:], env=environ, cwd=cwd,
                                           transport_kwargs={"limit": 64 * 2**20,
                                                             "stderr": asyncio.subprocess.DEVNULL if quiet else None}) as (conn, proc):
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
            servers = [HttpMcpServer(name=SERVER_NAME, url=url, headers=[])] if url else []
            try:
                session = await asyncio.wait_for(conn.new_session(cwd=cwd, mcp_servers=servers, **meta), 180)
            except acp.RequestError as e:
                if spec.login and re.search(r"auth|api key|log ?in", str(e), re.I):
                    raise RuntimeError(f"not logged in ({e}). Log in with: {spec.login}") from e
                raise
            served = None
            if "claudeCode" not in meta and not spec.model_flag:
                option = _model_option(session)
                if model:
                    if option and model not in [o["id"] for o in _models(option)]:
                        raise RuntimeError(f"unknown model {model!r}; choose from: " + ", ".join(o["id"] for o in _models(option)))
                    await conn.set_config_option(config_id="model", session_id=session.session_id, value=model)
                served = model or (option and option.current_value)
            yield conn, session, init, served


def _model_option(session):
    return next((o for o in session.config_options or [] if o.id == "model"), None)


def _models(option) -> list[dict]:
    flat = [x for o in option.options for x in (getattr(o, "options", None) or [o])]  # options can be grouped
    return [{"id": o.value, "name": o.name} for o in flat]


async def check(agent: str) -> dict:
    """Whether an agent's CLI starts and is logged in, and which models it offers. Sends no prompt, so it uses no quota."""
    spec = AGENTS[agent]
    personal = bool(spec.personal) and (f := Path(spec.personal).expanduser()).is_file() and f.stat().st_size > 0
    with tempfile.TemporaryDirectory() as tmp:
        try:
            async with _session(spec, BenchClient(Path(tmp) / "log"), None, quiet=True) as (_, session, init, served):
                option = _model_option(session)
                listed = _models(option) if option else []
                return {"ok": True, "models": listed, "default": served, "personal": spec.personal if personal else None,
                        "version": init.agent_info and init.agent_info.version}
        except Exception as e:
            return {"ok": False, "error": str(e) or type(e).__name__, "models": []}


def check_renderer():
    """Scores from different renderers are not comparable, so never fall back to the plain one unasked."""
    from .render import probe

    name, why = probe()
    if name is None:
        raise SystemExit(f"cannot draw the scenes on this machine: {why}")
    if name != "filament" and os.environ.get("KINETIC_RENDERER") != name:
        raise SystemExit(f"only the plain {name} renderer works here, and its scores cannot be compared with others. "
                         f"To run anyway, set KINETIC_RENDERER={name}.\n{why}")
    return name


async def preflight(wanted: list[tuple[str, str | None]], say=print):
    """Stop before a sweep if an agent cannot run, instead of voiding every run. Claude is known to report this only later."""
    check_renderer()
    for agent in dict.fromkeys(a for a, _ in wanted if a in AGENTS and a != "claude"):
        c = await check(agent)
        if not c["ok"]:
            raise SystemExit(f"{agent} cannot run: {c['error']}")
        ids = {m["id"] for m in c["models"]}
        for _, m in (x for x in wanted if x[0] == agent and x[1] and ids and x[1] not in ids):
            raise SystemExit(f"{agent} has no model {m!r}; choose from: {', '.join(sorted(ids))}")
        if c["personal"]:
            say(f"note: {agent} adds your own {c['personal']} to every prompt, which can change the results. Move it away for clean runs.")


async def _drive(env: Env, server: ToolServer, spec: AgentSpec, client: BenchClient, model, timeout, use_api_key,
                 skills: dict[str, Path]):
    async with _session(spec, client, model, use_api_key, server.url, skills) as (conn, session, init, served):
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
        quota = ((getattr(reply, "field_meta", None) or {}).get("quota") or {}).get("model_usage") or []  # Gemini
        used = [x["model"] for x in quota if str(x.get("model")).startswith("gemini-")]
        client.log("quota", quota)
        mine = ((client.usage or {}).get("cumulativeUsage") or {}).get("models") or []  # Claude; a small helper model shows up too
        if mine:
            used = [max(mine, key=lambda x: x["usage"]["totalTokens"])["model"]]
        if other := [x for x in used if model and model.startswith("gemini-") and x != model]:
            raise RuntimeError(f"asked for {model}, but {other[0]} answered; your account may not have access to it")
        return {"agent_info": info and {"name": info.name, "version": info.version}, "served_model": "+".join(used) or served,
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
    # The agent's own time limit is enforced inside. This one catches an adapter that hangs before or after the agent's turn.
    deadline, late = time.time() + timeout + GRACE, False
    try:
        while child.is_alive() and not late:
            await asyncio.sleep(0.1)
            late = time.time() > deadline
    finally:
        if child.is_alive():
            # In a thread, so the other episodes go on, and as one step, so a second Ctrl-C cannot leave it half done.
            await asyncio.shield(asyncio.get_running_loop().run_in_executor(None, kill_tree, child.pid))
        while child.is_alive():  # not join(), which would hold up the other episodes
            await asyncio.sleep(0.05)
        child.join()
    if not (run_dir / "result.json").exists():
        crash = dict(task=task_id, seed=seed, success=False, score=None, goals={}, violations={}, answer=None,
                     end_reason="crash", tool_calls=0, agent=agent, model=model, valid=False,
                     skills_digest=skills_digest(load_skills(skills)) if skills else None,
                     void_reason=f"stopped: still not finished {GRACE} s after the time limit" if late else
                     f"episode process died with exit code {child.exitcode}; see process.log")
        (run_dir / "result.json").write_text(json.dumps(crash, indent=2))
    return json.loads((run_dir / "result.json").read_text())


def descendants(pid: int) -> list[int]:
    """Every process below `pid`. Episodes share the sweep's process group, so that stopping the sweep stops them too."""
    try:
        rows = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, timeout=10).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return []
    below = {}
    for child, parent in (map(int, r.split()) for r in rows):
        below.setdefault(parent, []).append(child)
    found = [pid]
    for p in found:
        found += below.get(p, [])
    return found[1:]


def kill_tree(pid: int):
    for p in [pid, *descendants(pid)]:  # all looked up first: once the parent is gone they cannot be found
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, signal.SIGKILL)


def _child(*args):
    with open(args[3] / "process.log", "w") as log:  # the agent's CLI and the renderer are chatty
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    try:
        asyncio.run(_episode(*args))
    except Exception:
        traceback.print_exc()
        code = 1
    else:
        code = 0
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # Filament aborts when it is torn down from another thread than it was used in, which a Mac reports as a crash


async def _episode(agent, task_id, seed, run_dir: Path, model, timeout, use_api_key, skills, sign):
    spec, skills = AGENTS.get(agent) or AgentSpec(agent), load_skills(skills)
    pool, t0, extra, error = ThreadPoolExecutor(1), time.time(), {}, None
    loop, client = asyncio.get_running_loop(), BenchClient(run_dir / "acp.jsonl", skills)
    client.log("run", {"agent": agent, "model": model})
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
                  personal_instructions=bool(spec.personal) and Path(spec.personal).expanduser().is_file(),
                  skills=list(skills), skills_digest=skills_digest(skills) if skills else None,
                  skills_used=sorted(client.skills_used), agent_text=client.text, usage=client.usage, wall_seconds=round(time.time() - t0, 1),
                  finished_at=round(time.time()), **extra)
    if void:
        result.update(success=False, score=None)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
