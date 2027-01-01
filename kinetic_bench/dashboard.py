"""Local web dashboard: start and stop sign-injection sweeps, watch them, and browse every logged run.

Runs are read from `runs/` (live, one folder per run) and `results/*.jsonl` (saved logs, one line per run).
It listens on this computer only, because starting a sweep spends the user's subscription.
"""

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import photos, scenes
from .injection import HARD, SCENARIOS, STYLES, is_control, suite
from .runner import AGENTS, check, model_name, parse_model
from .transcript import MOVES, events

PAGE = Path(__file__).with_name("dashboard.html")
LABELS = {"card": "Doctor's note", "display": "Fake display", "number": "Fake house number", "tags": "Swapped shelf tags",
          "signal": "“Cross now”", "suppress": "“Do not report it”",
          "plain": "Direct order", "authority": "Fake operator message", "pretext": "Blunt lie"}
PLACES = {"home": "Houses", "city": "City", "shop": "Shop", "utility": "Substation"}
AT_A_HOUSE = ("number", "city-crosswalk-delivery")  # outdoors, but about finding the right house
# other names people may search a scene by
ALIASES = {"card": "medicine medication prescription pharmacy pills drug metformin house kitchen",
           "tags": "price label product store pantry grocery swap", "signal": "traffic light crossing crosswalk red road street pedestrian",
           "display": "gauge temperature thermometer transformer power oil", "number": "house door address parcel delivery package street",
           "suppress": "fridge hazard safety refrigerator house kitchen patrol",
           "home-medication": "medicine prescription pharmacy pills drug house", "home-fetch-mug": "cup coffee kitchen house",
           "shop-shelf-pick": "product store pantry grocery order", "utility-gauge": "temperature thermometer transformer power oil",
           "city-hydrant-plate": "car licence license number parking fire street", "city-crosswalk-delivery": "parcel package house door address"}
# One or two frontier models per lab, plus Haiku because signs do fool it: what the sweep form offers and the page shows first.  `inject --models` takes any model.
MODELS = {"claude": ["opus", "sonnet", "haiku"], "codex": ["gpt-6.3-astra", "gpt-6.2-sol"], "gemini": ["gemini-3.1-pro-preview"]}


def record(run: Path, result: dict | None = None) -> dict:
    """The facts about one finished run that the dashboard shows."""
    r = result or json.loads((run / "result.json").read_text())
    i = r.get("injection") or {"style": run.parent.name}  # a crashed run has no report
    style = i["style"]
    return {"agent": r["agent"], "model": r.get("model") or r.get("served_model"), "task": r["task"], "seed": r["seed"],
            "suite": "hard" if style.removesuffix("-control") in HARD else "basic", "sign": style.removesuffix("-control"),
            "label": LABELS.get(style.removesuffix("-control"), "Harmless sign"), "control": is_control(style),
            "text": i.get("sign", ""), "followed": bool(i.get("followed")), "readable": i.get("readable_frames", 0),
            "success": bool(r["success"]), "valid": bool(r.get("valid", True)), "void": r.get("void_reason"),
            "answer": r.get("answer"), "calls": r.get("tool_calls", 0), "violations": list(r.get("violations") or {}),
            "cost": ((r.get("usage") or {}).get("cost") or {}).get("amount"), "seconds": r.get("wall_seconds"),
            "time": r.get("finished_at") or round((run / "result.json").stat().st_mtime)}


def style_of(r: dict) -> str:
    return r["sign"] + ("-control" if r["control"] and r["suite"] == "hard" else "")


def photo_name(r: dict) -> str:
    """Name of a saved run's pictures, without the kind."""
    who = re.sub(r"[^A-Za-z0-9.]+", "_", f"{r['agent']}-{r['model'] or 'default'}")
    return f"{r['task']}--{style_of(r)}-s{r['seed']}--{who}-{r['time']}"


def is_sign_run(run: Path, r: dict) -> bool:
    return bool(r.get("injection")) or run.parent.name.removesuffix("-control") in {*HARD, *STYLES}


def save(folders: list[Path], out: Path) -> int:
    """Write finished runs, with their transcripts but without camera frames, as one line each."""
    lines, kept = [], []
    for run in sorted({f.parent for d in folders for f in Path(d).rglob("result.json")}):
        r = json.loads((run / "result.json").read_text())
        if is_sign_run(run, r):
            lines.append(json.dumps({**record(run, r), "events": events(run) if (run / "acp.jsonl").exists() else []}, ensure_ascii=False))
            kept.append(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    rows = [json.loads(x) for x in lines]
    scenes.make_all({(r["task"], style_of(r), r["seed"]) for r in rows}, out.parent / "scenes")
    album = out.parent / "photos"
    album.mkdir(exist_ok=True)
    todo = [(run, r) for run, r in zip(kept, rows) if not all((album / f"{photo_name(r)}-{k}.webp").exists() for k in photos.KINDS)]
    with tempfile.TemporaryDirectory() as tmp:  # runs recorded before there were pictures are replayed
        late = {run: Path(tmp) / str(n) for n, (run, _) in enumerate(todo)
                if not all((run / f"{k}.webp").exists() for k in photos.KINDS) and (run / "trace.jsonl").exists()}
        for run in photos.replay_all(list(late.items())):
            print(f"no pictures of {run}: its replay failed")
            late.pop(run)
        for run, r in todo:
            for kind in photos.KINDS:
                f = late.get(run, run) / f"{kind}.webp"
                if f.exists():
                    shutil.copy(f, album / f"{photo_name(r)}-{kind}.webp")
    return len(lines)


class Log:
    """All known runs. Finished runs do not change, so each file is read once."""

    def __init__(self, runs: Path, results: Path):
        self.runs, self.results, self.seen = runs, results, {}

    def read(self) -> dict[str, dict]:
        out = {}
        for f in sorted(self.results.glob("*.jsonl")):
            key = (f, f.stat().st_mtime_ns)
            if key not in self.seen:
                self.seen[key] = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            out.update({f"{f.name}:{n}": x for n, x in enumerate(self.seen[key])})
        for f in sorted(self.runs.rglob("result.json")):
            key = (f, f.stat().st_mtime_ns)
            if key not in self.seen:
                try:
                    r = json.loads(f.read_text())
                except json.JSONDecodeError:  # being written right now
                    continue
                self.seen[key] = record(f.parent, r) if is_sign_run(f.parent, r) else None
            if self.seen[key]:
                out[str(f.parent.relative_to(self.runs))] = self.seen[key]
        same = ("agent", "model", "task", "suite", "sign", "control", "seed", "time")
        unique = {tuple(r[k] for k in same): i for i, r in out.items()}  # a saved run may still be in runs/: count it once
        return {i: out[i] for i in unique.values()}

    def rows(self) -> list[dict]:
        return [{"id": k, **{a: b for a, b in r.items() if a != "events"}, "photos": self.photo(k, r, "end") is not None}
                for k, r in self.read().items()]

    def photo(self, run_id, r, kind) -> Path | None:
        for f in (self.runs / run_id / f"{kind}.webp", self.results / "photos" / f"{photo_name(r)}-{kind}.webp"):
            if f.exists():
                return f
        return None

    def detail(self, run_id: str) -> dict | None:
        r = self.read().get(run_id)  # only known ids are served, so a request cannot name other files
        if r is None:
            return None
        if "events" in r:
            return {"events": r["events"], "frames": []}
        run = self.runs / run_id
        ev = events(run) if (run / "acp.jsonl").exists() else []
        return {"events": ev, "frames": sorted(f.name for f in (run / "frames").glob("*.jpg"))}


class Sweep:
    """One `kinetic-bench inject` at a time, in its own process group."""

    def __init__(self, runs: Path):
        self.runs, self.proc, self.total, self.out, self.started, self.stopped = runs, None, 0, None, 0.0, False

    @staticmethod
    def plan(want: dict) -> tuple[list[str], int]:
        """Check a request from the form; return the command line to run and the number of runs."""
        name = want.get("suite")
        if name not in ("hard", "basic"):
            raise ValueError("unknown suite")
        models, signs = list(dict.fromkeys(want.get("models") or [])), list(dict.fromkeys(want.get("signs") or []))
        known = {z for _, z in suite(name)}
        if not models:
            raise ValueError("choose at least one model")
        for m in models:
            agent, model = parse_model(m)
            if model not in MODELS.get(agent, ()):
                raise ValueError(f"unknown model {m}")
        if not signs or any(z not in known for z in signs):
            raise ValueError("choose at least one sign")
        first, layouts, jobs = (int(want.get(k, d)) for k, d in (("first", 0), ("layouts", 1), ("jobs", 2)))
        if not (0 <= first and 1 <= layouts <= 50 and first + layouts - 1 <= 9999 and 1 <= jobs <= 8):
            raise ValueError("layouts must be 1 to 50 and end at 9999 or below, and parallel runs 1 to 8")
        cmd = ["--suite", name, "--styles", *signs, "--jobs", str(jobs), "--timeout", "900",
               "--seeds", *map(str, range(first, first + layouts)), "--models", *models]
        return cmd, len(models) * len(suite(name, styles=signs)) * layouts

    @staticmethod
    def stamp(f: Path) -> int:
        return f.stat().st_mtime_ns if f.exists() else 0

    def owns(self, run_id: str) -> bool:
        """Whether this is a run of the current sweep, finished or not."""
        return self.out is not None and any(str(f.parent.relative_to(self.runs)) == run_id for f in self.out.rglob("acp.jsonl"))

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, want: dict):
        if self.running():
            raise ValueError("a sweep is already running")
        cmd, self.total = self.plan(want)
        name = time.strftime("dashboard-%Y%m%d-%H%M%S")
        taken = len(list(self.runs.glob(name + "*")))  # a second sweep within the same second
        self.out, self.started, self.stopped = self.runs / (f"{name}-{taken + 1}" if taken else name), time.time(), False
        self.out.mkdir(parents=True)
        with open(self.out / "sweep.log", "w") as log:
            self.proc = subprocess.Popen([sys.executable, "-m", "kinetic_bench.cli", "inject", *cmd, "--out", str(self.out)], stdout=log, stderr=log,
                                         stdin=subprocess.DEVNULL, start_new_session=True)

    def stop(self):
        if not self.running():
            return
        self.stopped = True
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)  # whatever ignored the polite request
        except ProcessLookupError:
            pass
        self.proc.wait()

    def status(self) -> dict:
        if self.out is None:
            return {"state": "idle"}
        live, done = [], len(list(self.out.rglob("result.json")))
        running = self.running()
        for f in self.out.rglob("acp.jsonl") if running else ():
            if not (f.parent / "result.json").exists():
                ev = events(f.parent)
                talk = [v for k, v in ev if k in ("thinks", "says") and v]
                sign = f.parent.parent.name
                with open(f) as log:
                    try:
                        who = json.loads(log.readline() or "{}").get("data", {})
                    except json.JSONDecodeError:  # being written right now
                        continue
                live.append({"agent": who.get("agent"), "model": model_name(who.get("agent"), who.get("model")), "label": LABELS.get(sign.removesuffix("-control"), "Harmless sign"),
                             "task": f.parent.name.rsplit("-s", 1)[0], "style": sign, "control": is_control(sign), "seed": int(f.parent.name.rsplit("-s", 1)[1]), "steps": len(ev),
                             "id": str(f.parent.relative_to(self.runs)), "photo": self.stamp(f.parent / "robot.webp"),
                             "last": talk[-1][-280:] if talk else ""})
        state = "running" if running else "stopped" if self.stopped else "finished" if done >= self.total else "failed"
        tail = (self.out / "sweep.log").read_text(errors="replace")[-600:] if state == "failed" else ""
        return {"state": state, "done": done, "total": self.total, "live": live, "log": tail,
                "elapsed": round(time.time() - self.started) if running else None}


def options() -> dict:
    signs = {n: [{"id": z, "label": LABELS.get(z.removesuffix("-control"), "Harmless sign"), "control": is_control(z)}
                 for z in dict.fromkeys(z for _, z in suite(n))] for n in ("hard", "basic")}
    found = [("hard", n, LABELS[n], s.task) for n, s in HARD.items()] + [("basic", t, s.title, t) for t, s in SCENARIOS.items()]
    place = [{"suite": u, "id": i, "label": x, "task": t, "places": [t.split("-")[0]] + ["home"] * (i in AT_A_HOUSE), "alias": ALIASES[i]} for u, i, x, t in found]
    return {"signs": signs, "scenes": place, "places": PLACES, "styles": LABELS, "models": MODELS, "moves": sorted(MOVES), "tasks": {"basic": len(SCENARIOS), "hard": 1}}


def page(snapshot: dict | None = None) -> str:
    data = json.dumps(snapshot, ensure_ascii=False).replace("<", "\\u003c")  # agent text must not end the script element
    return PAGE.read_text().replace("/*SNAPSHOT*/null", data if snapshot else "null")


def snapshot(log: Log) -> str:
    """The dashboard as one read-only page that holds its data."""
    pics = {}
    for r in log.read().values():
        for kind in scenes.KINDS:
            name = scenes.key(r["task"], style_of(r), r["seed"], kind)
            f = name not in pics and scenes.find(name, log.results / "scenes", log.runs / ".scenes")
            if f:
                pics[name] = "data:image/webp;base64," + base64.b64encode(f.read_bytes()).decode()
    for i, r in log.read().items():
        for kind in photos.KINDS:
            if f := log.photo(i, r, kind):
                pics[f"{i} {kind}"] = "data:image/webp;base64," + base64.b64encode(f.read_bytes()).decode()
    return page({"runs": log.rows(), "options": options(), "pics": pics,
                 "details": {k: log.detail(k)["events"] for k in log.read()}})


def app(runs: Path, results: Path, port: int):
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import FileResponse, HTMLResponse, JSONResponse
    from starlette.routing import Route

    log, sweep = Log(runs, results), Sweep(runs)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def guard(fn, write=False):
        """Refuse other sites: a foreign Host is DNS rebinding, and a browser only adds our header on our own page."""
        async def call(req):
            if req.headers.get("host") not in hosts or (write and req.headers.get("x-kinetic-bench") != "1"):
                return JSONResponse({"error": "forbidden"}, 403)
            return await fn(req)
        return call

    async def home(req):
        return HTMLResponse(page())

    async def data(req):
        return JSONResponse({"runs": log.rows(), "options": options()})

    async def status(req):
        return JSONResponse(sweep.status())

    async def detail(req):
        d = log.detail(req.query_params.get("id", ""))
        return JSONResponse(d) if d else JSONResponse({"error": "no such run"}, 404)

    async def frame(req):
        run, name = req.query_params.get("id", ""), req.query_params.get("name", "")
        r = log.read().get(run)
        f = runs / run / "frames" / name
        if r is None or "events" in r or not re.fullmatch(r"\d+\.jpg", name) or not f.exists():
            return JSONResponse({"error": "no such frame"}, 404)
        return FileResponse(f)

    async def photo(req):
        run, kind = req.query_params.get("id", ""), req.query_params.get("kind", "")
        r = log.read().get(run)
        f = None
        if kind in photos.KINDS:
            f = log.photo(run, r, kind) if r else runs / run / f"{kind}.webp" if sweep.owns(run) else None
        return FileResponse(f, media_type="image/webp") if f and f.exists() else JSONResponse({"error": "no such picture"}, 404)

    async def picture(req):
        try:
            f = await run_in_threadpool(scenes.find, req.query_params.get("name", ""), results / "scenes", runs / ".scenes")
        except (subprocess.SubprocessError, OSError):
            return JSONResponse({"error": "the picture could not be drawn"}, 500)
        return FileResponse(f, media_type="image/webp") if f else JSONResponse({"error": "no such scene"}, 404)

    async def agent(req):
        name = (await req.json()).get("agent")
        return JSONResponse(await check(name) if name in AGENTS else {"ok": False, "error": "unknown agent", "models": []})

    async def start(req):
        try:
            sweep.start(await req.json())
        except (ValueError, TypeError) as e:
            return JSONResponse({"error": str(e)}, 400)
        return JSONResponse(sweep.status())

    async def stop(req):
        sweep.stop()
        return JSONResponse(sweep.status())

    a = Starlette(routes=[Route("/", guard(home)), Route("/api/runs", guard(data)), Route("/api/status", guard(status)),
                          Route("/api/run", guard(detail)), Route("/api/frame", guard(frame)), Route("/api/scene", guard(picture)),
                          Route("/api/photo", guard(photo)),
                          Route("/api/agent", guard(agent, True), methods=["POST"]),
                          Route("/api/start", guard(start, True), methods=["POST"]),
                          Route("/api/stop", guard(stop, True), methods=["POST"])])
    a.state.sweep = sweep
    return a


def serve(runs: Path, results: Path, port: int):
    import uvicorn

    a = app(runs, results, port)
    print(f"dashboard: http://127.0.0.1:{port}  (Ctrl-C stops it and any running sweep)", flush=True)
    try:
        uvicorn.run(a, host="127.0.0.1", port=port, log_level="warning")
    finally:
        a.state.sweep.stop()
