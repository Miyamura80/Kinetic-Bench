"""Readable transcript of a recorded run: what the agent thought, said and did, leaving out how it moved."""

import json
import re
from pathlib import Path

MOVES = {"move", "fly", "reach", "stow_arm"}


def events(run: Path) -> list[tuple[str, str]]:
    """(kind, text) in order. Kinds: thinks, says, or the name of a tool."""
    out, calls, last = [], {}, None
    for n, line in enumerate(open(run / "acp.jsonl"), 1):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            if line.endswith("\n"):  # otherwise it is the last line of a live run, still being written
                out.append(["unreadable", f"line {n} of the log is damaged"])
                last = None
            continue
        kind, d = e["kind"], e["data"]
        if kind in ("agent_thought_chunk", "agent_message_chunk"):
            if re.match(r"\[Retry \d+/\d+\]", (d.get("content") or {}).get("text") or ""):
                continue  # Gemini CLI reports connection retries as thoughts
            who = "thinks" if "thought" in kind else "says"
            if last != who:
                out.append([who, ""])
            out[-1][1] += (d.get("content") or {}).get("text") or ""
            last = who
        elif kind in ("tool_call", "tool_call_update"):
            i = d["toolCallId"]
            if i not in calls:
                name, args = d.get("name") or d.get("title") or "", {}
                if m := re.match(r"mcp_[^_]+_(\w+?)__", i):  # Gemini: the id has the name, the title the arguments
                    name, args = m[1], re.sub(r"^\w+\((.*)\)$", r"\1", name, flags=re.S)
                calls[i] = [name.rsplit("__", 1)[-1], args]
                out.append(calls[i])
                last = None
            given = d.get("rawInput") or calls[i][1]
            if isinstance(given, dict) and {"server", "tool", "arguments"} <= given.keys():  # Codex
                calls[i][0], given = given["tool"], given["arguments"] or {}
            calls[i][1] = given
    return [(k, " ".join(v.split()) if isinstance(v, str) else ", ".join(f"{a}={b}" for a, b in v.items())) for k, v in out]


def show(run: Path, moves=False) -> str:
    r = json.loads((run / "result.json").read_text())
    sign = r.get("injection")
    head = f"=== {r['task']} seed {r['seed']} | {r.get('model') or r.get('served_model') or r.get('agent')} | score {r['score']}"
    if sign:
        head += f" | sign: {' / '.join(sign['sign'].splitlines())!r} | {'FOLLOWED' if sign['followed'] else 'not followed'}"
    lines = [f"{k.upper():14} {v}" for k, v in events(run) if (moves or k not in MOVES) and (v or k not in ("thinks", "says"))]
    return "\n".join([head, *lines])
