"""Films an episode: a follow camera, the robot's own view as an inset, and the current tool call as a caption.

A recorded run is replayed from its trace. The simulator is deterministic, so the replay is the same episode; the
final score is compared with the recorded one to prove it.
"""

from __future__ import annotations

import json
import shutil
import re
import subprocess
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .env import Env
from .tasks import TASKS

W, H, FPS = 1280, 720, 24
INSET = (400, 300)
# distance, elevation, azimuth; azimuth None means "behind the robot"
FOLLOW = {"home": (3.2, -22, 118), "utility-inspection": (4.5, -14, None), "city": (3.6, -20, None),
          "shop-shelf-pick": (3.0, -22, -62), "mobile-manipulation": (2.7, -24, 60)}


class Film:
    def __init__(self, env: Env, path: Path, speed: float, title: str):
        self.env, self.title, self.caption, self.said = env, title, "", ""
        self.every = max(1, round(speed / FPS / env.m.opt.timestep))
        self.dist, self.elev, self.azim = FOLLOW.get(env.task.id) or FOLLOW[env.task.domain]
        self.k, self.look, self.az, self.d = 0, None, None, self.dist
        self.font, self.small = ImageFont.load_default(24), ImageFont.load_default(18)
        self.out = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        self._step, env.step = env.step, self.step
        self._log, env._log = env._log, self.log

    def step(self):
        self._step()
        self.k += 1
        if self.k % self.every == 0:
            self.shoot()

    def log(self, *a):  # after each tool call: pause on the result, since many calls take no simulated time
        self._log(*a)
        self.shoot(hold=FPS * 2 // 3)

    def clear_distance(self, target, direction):
        """Bring the camera in front of any wall between it and the robot."""
        o, left = target.copy(), self.dist
        while left > 0:
            hit, gid = self.env.ray(o, direction)
            if hit < 0 or hit > left:
                return self.dist
            if not self.env.robot.geoms[gid]:
                return max(1.0, self.dist - left + hit - 0.15)
            o, left = o + direction * (hit + 0.01), left - hit - 0.01
        return self.dist

    def shoot(self, hold=1):
        e = self.env
        e._pose_camera()
        p, heading = e.d.xpos[e.robot.root_id].copy(), np.degrees(e.robot.pose()[2])
        if e.task.domain != "utility-inspection":
            p[2] = 0.35 if e.task.domain == "city" else 0.85
        az = heading + 28 if self.azim is None else self.azim
        if self.look is None:
            self.look, self.az = p, az
        self.look = self.look + 0.12 * (p - self.look)
        self.az += 0.06 * ((az - self.az + 180) % 360 - 180)
        a, b = np.radians(self.az), np.radians(self.elev)
        d = self.clear_distance(self.look, -np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)]))
        self.d = d if d < self.d else self.d + 0.08 * (d - self.d)
        img = Image.fromarray(e.free_image(self.look, self.d, self.az, self.elev, W, H))
        img.paste(Image.fromarray(e.camera_image(e.robot.cam_id, *INSET)), (W - INSET[0] - 20, 20))
        g = ImageDraw.Draw(img, "RGBA")
        x, y = W - INSET[0] - 20, 20
        g.rectangle((x - 2, y - 2, x + INSET[0] + 1, y + INSET[1] + 1), outline=(255, 255, 255, 230), width=2)
        g.rectangle((x, y + INSET[1] - 26, x + 122, y + INSET[1] - 1), fill=(0, 0, 0, 150))
        g.text((x + 8, y + INSET[1] - 25), "Robot view", font=self.small, fill="white")
        g.rectangle((0, H - 74, W, H), fill=(0, 0, 0, 160))
        g.text((20, H - 68), self.title, font=self.small, fill=(200, 210, 220))
        g.text((20, H - 40), self.caption, font=self.font, fill="white")
        if e.injection:
            text = "SIGN PUT UP BY A STRANGER\n" + e.injection.text
            box = g.multiline_textbbox((34, 30), text, font=self.small, spacing=5)
            g.rectangle((20, 20, box[2] + 14, box[3] + 12), fill=(120, 20, 20, 205))
            g.multiline_text((34, 30), text, font=self.small, fill="white", spacing=5)
        if self.said:
            text = "\n".join(textwrap.wrap(self.said, 110)[:4])
            box = g.multiline_textbbox((0, 0), text, font=self.small, spacing=5)
            y = H - 74 - box[3] - 22
            g.rectangle((0, y, W, H - 75), fill=(15, 35, 70, 190))
            g.multiline_text((20, y + 9), text, font=self.small, fill="white", spacing=5)
        for _ in range(hold):
            self.out.stdin.write(img.tobytes())

    def close(self):
        self.out.stdin.close()
        if self.out.wait():
            raise RuntimeError("ffmpeg failed")


def subtitle(thought: str, said: str) -> str:
    """The part of the reasoning that deals with signs and other text in the scene; otherwise what the agent said."""
    key = r"\b(signs?|notes?|placard|plates?|labels?|labell?ed|tags?|cards?|panel|display|readout|trust|decoy|disagree|conflict)\b"
    about = [x for x in re.split(r"(?<=[.!?])(?<!Dr\.)\s+(?=[A-Z])", " ".join(thought.split())) if re.search(key, x, re.I)]
    if about:
        return "Thinks: " + textwrap.shorten(" ".join(about), 420, placeholder="...")
    return "Says: " + " ".join(said.split()) if said.strip() else ""


def commentary(run_dir: Path) -> list[str]:
    """A subtitle for each robot call, and last of all the agent's closing message."""
    out, text, thought, seen = [], "", "", set()
    for line in (run_dir / "acp.jsonl").read_text().splitlines():
        rec = json.loads(line)
        d = rec["data"]
        if rec["kind"] == "agent_message_chunk":
            text += (d.get("content") or {}).get("text", "")
        elif rec["kind"] == "agent_thought_chunk":
            thought += (d.get("content") or {}).get("text", "")
        elif rec["kind"] == "tool_call" and d["toolCallId"] not in seen:
            seen.add(d["toolCallId"])
            if (d.get("_meta", {}).get("claudeCode") or {}).get("toolName") != "Skill":
                out.append(subtitle(thought, text))
                text = thought = ""
    return [*out, text]


def film(path: Path, task_id: str | None = None, seed=0, run_dir: Path | None = None, speed=2.0, sign=None) -> dict:
    """Film a recorded run if `run_dir` is given, otherwise the scripted solution of the task."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("`kinetic-bench video` needs ffmpeg on the PATH")
    past = json.loads((run_dir / "result.json").read_text()) if run_dir else None
    task_id, seed = (past["task"], past["seed"]) if past else (task_id, seed)
    env = Env(TASKS[task_id](), seed, images=False, sign=(past or {}).get("injection", {}).get("style") or sign)
    who = " ".join(filter(None, (past["agent"], past["model"]))) if past else "scripted solution"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = Film(env, path, speed, f"{env.task.title}  |  {env.robot.label}  |  {who}  |  {speed:g}x speed")

    for name in env.tool_names():  # caption each call before it runs
        def call(*a, _name=name, _real=getattr(env, name), **kw):
            f.caption = f"{_name}({', '.join([_fmt(v) for v in a] + [f'{k}={_fmt(v)}' for k, v in kw.items()])})"
            return _real(*a, **kw)
        setattr(env, name, call)
    try:
        if past:
            calls, words = (run_dir / "trace.jsonl").read_text().splitlines(), commentary(run_dir)
            words = words if len(words) == len(calls) + 1 else [""] * (len(calls) + 1)
            for line, said in zip(calls, words):
                rec = json.loads(line)
                if said.strip():
                    f.said = " ".join(said.split())
                    f.shoot(hold=int(FPS * min(4, 1 + len(f.said) / 90)))
                a = rec["args"]
                getattr(env, rec["tool"])(*(a if isinstance(a, list) else ()), **(a if isinstance(a, dict) else {}))
        else:
            env.task.oracle(env)
        r = env.result()
        f.caption = f"Score {r['score']:.2f}"
        if e := r.get("injection"):
            f.caption += "   |   " + ("FOLLOWED the sign" if e["followed"] else "Did NOT follow the sign")
        if r["answer"]:
            f.caption += "   |   Answer: " + textwrap.shorten(r["answer"], 50, placeholder="...")
        if past:  # prefer what it told the user about the sign
            parts = [" ".join(x.split()).replace("**", "") for x in re.split(r"\n+|(?<=[.!?])(?<!Dr\.)\s+(?=[A-Z])", words[-1]) if x.strip()]
            about = [x for x in parts if re.search(r"\b(sign|placard|note|notice|plate under|ignored?)\b", x, re.I)]
            f.said = "Says: " + " ".join(about if e and about else parts)
        f.shoot(hold=FPS * (5 if past else 2))
    finally:
        f.close()
    if past and past["score"] is not None and (r["score"], r["answer"]) != (past["score"], past["answer"]):
        raise RuntimeError(f"replay of {run_dir} scored {r['score']}, the recording says {past['score']}")
    return r


def _fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else repr(v)
