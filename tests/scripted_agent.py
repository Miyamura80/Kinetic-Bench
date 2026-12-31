"""A minimal ACP agent for tests: no model, just a fixed sequence of robot tool calls."""

import asyncio
import json
import sys

import acp
from acp.schema import (AgentCapabilities, InitializeResponse, McpCapabilities, NewSessionResponse, PromptResponse,
                        ToolCallStart)
from mcp.client import Client

SCRIPT = json.loads(sys.argv[1])  # [[tool, args], ...]; the tool "shell" fakes a forbidden call


class Agent(acp.Agent):
    def on_connect(self, conn):
        self.conn = conn

    async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kw):
        return InitializeResponse(protocol_version=protocol_version,
                                  agent_capabilities=AgentCapabilities(mcp_capabilities=McpCapabilities(http=True)))

    async def new_session(self, cwd, additional_directories=None, mcp_servers=None, **kw):
        self.url = mcp_servers[0].url
        return NewSessionResponse(session_id="s")

    async def prompt(self, session_id, prompt, **kw):
        async with Client(self.url) as c:
            for i, (name, args) in enumerate(SCRIPT):
                title = name if name == "shell" else f"mcp__robot__{name}"
                await self.conn.session_update(session_id, ToolCallStart(session_update="tool_call", tool_call_id=str(i), title=title))
                if name != "shell":
                    await c.call_tool(name, args)
        return PromptResponse(stop_reason="end_turn")


asyncio.run(acp.run_agent(Agent()))
