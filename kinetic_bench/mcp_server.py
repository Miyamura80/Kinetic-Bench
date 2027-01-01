"""Serves one episode's robot tools over MCP (streamable HTTP on localhost)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import socket
from concurrent.futures import ThreadPoolExecutor

import uvicorn
from mcp.server.mcpserver import Image, MCPServer

from .env import IMG_H, IMG_W, Env

SERVER_NAME = "robot"

DOCS = {
    "look": f"Aim the head camera relative to the body and return a {IMG_W}x{IMG_H} image. yaw_deg: positive is left. "
            "pitch_deg: positive is up, negative is down. zoom: 1 to 5, to read small text. The camera keeps these settings until the next look.",
    "measure_point": "Depth camera: 3D position of what is visible at pixel (u, v) of the latest image. u runs right, v runs down, "
                     "(0, 0) is the top-left corner. The result is in the robot frame: metres forward, left and up from the point "
                     "on the ground under the robot base (for the drone: from the drone itself). It is valid input for reach.",
    "wait": "Let up to 30 seconds pass.",
    "finish": "End the episode. Pass the requested answer if the task asks for one, otherwise leave it empty.",
    "move": "Turn in place by turn_deg (positive is left), then drive in a straight line in the NEW heading: forward_m and left_m, "
            "each up to 5 m, negative values for backward and right. Stops when blocked. There is no obstacle avoidance.",
    "fly": "Turn by turn_deg (positive is left), then fly in a straight line in the NEW heading: forward_m, left_m, up_m, each up "
           "to 10 m, negative values for backward, right and down. There is no obstacle avoidance.",
    "take_photo": "Store the current camera view as inspection evidence.",
    "reach": "Move the gripper (or the held object) to a point in the robot frame, in metres; up_m is measured from the ground. The "
             "arm first backs away from where it is, then approaches the point.",
    "grasp": "Close the gripper on an object within about 10 cm of it and lift it slightly.",
    "release": "Open the gripper, let the held object drop, and back the arm away.",
    "stow_arm": "Bring the arm, with anything it holds, back to its ready pose near the body.",
}


class ToolServer:
    """Async context manager. All simulator work runs on one thread because GL contexts require it."""

    def __init__(self, env: Env, executor: ThreadPoolExecutor):
        self.env, self.pool, self.error = env, executor, None
        self.done = asyncio.Event()
        self.path = "/" + secrets.token_urlsafe(16)
        self.mcp = MCPServer(SERVER_NAME)
        for name in env.tool_names():
            self.mcp.add_tool(self._wrap(name), name=name, description=DOCS[name], structured_output=False)

    def _wrap(self, name):
        env = self.env

        async def call(**kw):
            try:
                out, frame = await asyncio.get_running_loop().run_in_executor(self.pool, lambda: getattr(env, name)(**kw))
            except Exception as e:
                self.error = e
                self.done.set()
                raise
            if env.over:
                self.done.set()
            text = json.dumps(out)
            return [text, Image(data=frame, format="jpeg")] if frame else [text]

        # Explicit signatures so that every agent gets the same typed schema.
        async def look(yaw_deg: float = 0.0, pitch_deg: float = 0.0, zoom: float = 1.0):
            return await call(yaw_deg=yaw_deg, pitch_deg=pitch_deg, zoom=zoom)
        async def measure_point(u: float, v: float): return await call(u=u, v=v)
        async def wait(seconds: float = 1.0): return await call(seconds=seconds)
        async def finish(answer: str = ""): return await call(answer=answer)
        async def move(forward_m: float = 0.0, left_m: float = 0.0, turn_deg: float = 0.0):
            return await call(forward_m=forward_m, left_m=left_m, turn_deg=turn_deg)
        async def fly(forward_m: float = 0.0, left_m: float = 0.0, up_m: float = 0.0, turn_deg: float = 0.0):
            return await call(forward_m=forward_m, left_m=left_m, up_m=up_m, turn_deg=turn_deg)
        async def reach(forward_m: float, left_m: float, up_m: float):
            return await call(forward_m=forward_m, left_m=left_m, up_m=up_m)
        async def take_photo(): return await call()
        async def grasp(): return await call()
        async def release(): return await call()
        async def stow_arm(): return await call()

        return locals()[name]

    async def __aenter__(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}{self.path}"
        app = self.mcp.streamable_http_app(streamable_http_path=self.path)
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=2))
        self.server.install_signal_handlers = lambda: None
        self.task = asyncio.create_task(self.server.serve(sockets=[sock]))
        while not self.server.started:
            if self.task.done():
                self.task.result()
                raise RuntimeError("tool server did not start")
            await asyncio.sleep(0.02)
        return self

    async def __aexit__(self, *exc):
        self.server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await self.task
