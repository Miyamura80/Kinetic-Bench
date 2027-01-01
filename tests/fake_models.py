"""A stand-in for the OpenAI and Gemini servers, so that the real agent CLIs can be tested without an account.

It follows a script instead of thinking: [[tool, args], ...], then a closing sentence. `offered` collects the names of all
tools that the CLI offered to the model, and `models` the models it asked for.
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def names(tools) -> set[str]:
    """Tool names in an OpenAI or Gemini request, with the group they are in."""
    out = set()
    for t in tools or []:
        inner = t.get("functionDeclarations") or (t.get("tools") if t.get("type") == "namespace" else None)
        if inner is not None:
            out |= {(t["name"] + "/" if t.get("type") == "namespace" else "") + x["name"] for x in inner}
        else:
            out.add(t.get("name") or t.get("type") or next(iter(t)))
    return out


class FakeModels:
    def __init__(self, script):
        self.found = set()  # tools that came out of a tool search
        self.script, self.offered, self.models, self.texts, self.asked = script, set(), set(), [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a): ...

            def do_GET(self):
                self.reply(json.dumps({"models": [], "data": []}), "application/json")

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                if self.headers.get("content-encoding") == "zstd":
                    from compression import zstd
                    body = zstd.decompress(body)
                body = json.loads(body or b"{}")
                fake.asked.append(self.path)
                if "generateContent" in self.path.replace("streamG", "g") or "GenerateContent" in self.path:
                    self.gemini(body)
                elif self.path.endswith("/responses"):
                    self.openai(body)
                else:
                    self.reply("{}", "application/json")

            def reply(self, text, kind="text/event-stream"):
                data = text.encode()
                self.send_response(200)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def gemini(self, body):
                fake.models.add(re.search(r"models/([^:]+):", self.path)[1])
                mine = names(body.get("tools"))
                fake.offered |= mine
                fake.texts.append(json.dumps(body))
                n = sum("functionResponse" in p for c in body.get("contents", []) for p in c.get("parts", []))
                if mine and n < len(fake.script):
                    tool, args = fake.script[n]
                    full = next((x for x in mine if x == tool or x.endswith("_" + tool)), tool)
                    parts = [{"text": f"**Step {n}**\nI think about {tool}.", "thought": True}, {"text": f"Now {tool}. "},
                             {"functionCall": {"name": full, "args": args}}]
                else:
                    parts = [{"text": "All done."}]
                out = {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}],
                       "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 20, "totalTokenCount": 1020}}
                if "stream" in self.path:
                    self.reply(f"data: {json.dumps(out)}\r\n\r\n")
                else:
                    self.reply(json.dumps(out), "application/json")

            def openai(self, body):
                fake.models.add(body["model"])
                mine = names(body.get("tools")).union(*(names(x["tools"]) for x in body["input"] if x.get("type") == "additional_tools"))
                fake.offered |= mine
                fake.texts.append(json.dumps(body))
                n = sum(x.get("type") in ("function_call_output", "custom_tool_call_output") for x in body["input"])
                items = [{"type": "reasoning", "id": f"rs{n}", "summary": [{"type": "summary_text", "text": f"I think about step {n}."}]}]
                found = [t for x in body["input"] if x.get("type") == "tool_search_output" for t in x.get("tools") or []]
                mine |= names(found)
                fake.found |= names(found)
                if "tool_search" in mine and not found:
                    items.append({"type": "tool_search_call", "id": "ts", "call_id": "search", "execution": "client", "status": "completed",
                                  "arguments": {"query": "robot look finish", "limit": 20}})
                elif "functions/exec" in mine and n < len(fake.script):  # newer models call tools from a script
                    tool, args = fake.script[n]
                    items.append({"type": "custom_tool_call", "id": f"ct{n}", "call_id": f"call{n}", "namespace": "functions", "name": "exec",
                                  "input": f"const r = await tools.mcp__robot__{tool}({json.dumps(args)});\n"
                                           "for (const c of r.content) c.type === 'image' ? image(c) : text(c)"})
                elif n < len(fake.script):
                    tool, args = fake.script[n]
                    full = next((x for x in mine if re.split(r"/|__", x)[-1] == tool), tool)
                    group, _, name = full.rpartition("/")
                    items.append({"type": "function_call", "id": f"fc{n}", "call_id": f"call{n}", "name": name,
                                  "arguments": json.dumps(args), **({"namespace": group} if group else {})})
                else:
                    items.append({"type": "message", "id": "m", "role": "assistant", "content": [{"type": "output_text", "text": "All done."}]})
                ev = [{"type": "response.created", "response": {"id": f"r{n}"}}]
                for k, item in enumerate(items):
                    ev.append({"type": "response.output_item.added", "output_index": k, "item": {**item, **({"summary": []} if "summary" in item else {})}})
                    if "summary" in item:
                        ev += [{"type": "response.reasoning_summary_part.added", "item_id": item["id"], "output_index": k, "summary_index": 0},
                               {"type": "response.reasoning_summary_text.delta", "item_id": item["id"], "output_index": k, "summary_index": 0,
                                "delta": item["summary"][0]["text"]}]
                    ev.append({"type": "response.output_item.done", "output_index": k, "item": item})
                ev.append({"type": "response.completed", "response": {"id": f"r{n}", "usage": {
                    "input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400}, "output_tokens": 20,
                    "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 1020}}})
                self.reply("".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in ev))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()
