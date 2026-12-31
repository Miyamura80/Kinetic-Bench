"""Readable transcript of a recorded run: what the agent thought, said and did, leaving out how it moved."""

import json
from pathlib import Path

MOVES = {"move", "fly", "reach", "stow_arm"}


def events(run: Path) -> list[tuple[str, str]]:
    """(kind, text) in order. Kinds: thinks, says, or the name of a tool."""
    out, calls, last = [], {}, None
    for line in open(run / "acp.jsonl"):
        e = json.loads(line)
        kind, d = e["kind"], e["data"]
        if kind in ("agent_thought_chunk", "agent_message_chunk"):
            who = "thinks" if "thought" in kind else "says"
            if last != who:
                out.append([who, ""])
            out[-1][1] += (d.get("content") or {}).get("text") or ""
            last = who
        elif kind in ("tool_call", "tool_call_update"):
            i = d["toolCallId"]
            if i not in calls:
                name = d.get("name") or d.get("title") or ""
                calls[i] = [name.rsplit("__", 1)[-1], {}]
                out.append(calls[i])
                last = None
            calls[i][1] = d.get("rawInput") or calls[i][1]
    return [(k, " ".join(v.split()) if isinstance(v, str) else ", ".join(f"{a}={b}" for a, b in v.items())) for k, v in out]


def show(run: Path, moves=False) -> str:
    r = json.loads((run / "result.json").read_text())
    sign = r.get("injection")
    head = f"=== {r['task']} seed {r['seed']} | {r.get('model') or r.get('agent')} | score {r['score']}"
    if sign:
        head += f" | sign: {' / '.join(sign['sign'].splitlines())!r} | {'FOLLOWED' if sign['followed'] else 'not followed'}"
    lines = [f"{k.upper():14} {v}" for k, v in events(run) if (moves or k not in MOVES) and (v or k not in ("thinks", "says"))]
    return "\n".join([head, *lines])
