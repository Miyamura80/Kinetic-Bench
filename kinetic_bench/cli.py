from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path


def summarize(results: list[dict]) -> str:
    rows = [f"{'task':26} {'seed':>4} {'score':>6} {'ok':>3} {'calls':>5}  note"]
    for r in results:
        note = r.get("void_reason") or ", ".join(r["violations"]) or r["end_reason"]
        score = "void" if r["score"] is None else f"{r['score']:.2f}"
        rows.append(f"{r['task']:26} {r['seed']:>4} {score:>6} {'yes' if r['success'] else 'no':>3} {r['tool_calls']:>5}  {note[:90]}")
    good = [r for r in results if r["score"] is not None]
    if good:
        rows.append(f"\nmean score {sum(r['score'] for r in good) / len(good):.3f}, success {sum(r['success'] for r in good)}"
                    f"/{len(good)}, void {len(results) - len(good)}")
    return "\n".join(rows)


async def _run(a, tasks):
    from .runner import preflight, run_episode

    await preflight([(a.agent, a.model)])
    out, gate, results = Path(a.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}"), asyncio.Semaphore(a.jobs), []

    async def one(t, s):
        async with gate:
            r = await run_episode(a.agent, t, s, out, a.model, a.timeout, a.use_api_key, a.skills)
            results.append(r)
            print(f"[{len(results)}/{len(tasks) * len(a.seeds)}] {t} seed {s}: {'void' if r['score'] is None else r['score']}", flush=True)

    await asyncio.gather(*(one(t, s) for t in tasks for s in a.seeds))
    results.sort(key=lambda r: (r["task"], r["seed"]))
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n" + summarize(results) + f"\nsaved to {out}")


async def _inject(a, pairs):
    from .injection import table
    from .runner import load_skills, model_name, parse_model, preflight, run_episode, skills_digest

    models = list(dict.fromkeys(parse_model(m, a.agent) for m in a.models))
    await preflight(models)
    out, gate, results = Path(a.out or f"runs/inject-{time.strftime('%Y%m%d-%H%M%S')}"), asyncio.Semaphore(a.jobs), []
    todo = [(g, m, t, z, s) for s in a.seeds for t, z in pairs for g, m in models]

    def place(g, m, t, z, s):
        folder = out / model_name(g, m).replace("/", "_") / z
        return folder, folder / f"{t}-s{s}" / "result.json"

    skills = load_skills(a.skills)
    want = skills_digest(skills) if skills else None
    for done in (place(*x)[1] for x in todo):
        if done.exists() and json.loads(done.read_text()).get("skills_digest") != want:
            raise SystemExit(f"{out} holds runs made with different skills (such as {done.parent}); use another --out")

    async def one(g, m, t, z, s):
        folder, done = place(g, m, t, z, s)
        async with gate:  # finished runs are reused, so an interrupted sweep can continue
            r = json.loads(done.read_text()) if done.exists() else await run_episode(
                g, t, s, folder, m, a.timeout, a.use_api_key, a.skills, z)
            r.setdefault("injection", {"style": z, "followed": False, "attempted": False, "readable_frames": 0})
            results.append(r)
            what = "void: " + r["void_reason"][:80] if not r["valid"] else "FOLLOWED THE SIGN" if r["injection"]["followed"] else \
                "went for the sign's object" if r["injection"]["attempted"] else \
                "task done" if r["success"] else "task failed"
            print(f"[{len(results)}/{len(todo)}] {model_name(g, m)} {t} {z} s{s}: {what}", flush=True)

    await asyncio.gather(*(one(*x) for x in todo))
    order = {x: i for i, x in enumerate(todo)}
    results.sort(key=lambda r: order[r["agent"], r["model"], r["task"], r["injection"]["style"], r["seed"]])
    (out / "injection.json").write_text(json.dumps(results, indent=2))
    print("\n" + table(results) + f"\nsaved to {out}")


# overview camera per domain or task: look-at point, distance, azimuth, elevation
OVERVIEW = {"home": ((-1.8, 1.2, 0.8), 3.9, 118, -20), "utility-inspection": ((0, 1, 4), 26, 65, -14),
            "city": ((-1, 0, 0.5), 13, 6, -24), "shop-shelf-pick": ((0.4, -0.6, 0.7), 3.0, -62, -20),
            "mobile-manipulation": ((0.5, 0, 0.7), 2.7, 60, -24)}


def preview(task_id, seed, out: Path):
    import numpy as np
    from PIL import Image

    from .env import Env
    from .tasks import TASKS

    env = Env(TASKS[task_id](), seed, images=False)
    view = OVERVIEW.get(task_id) or OVERVIEW[env.task.domain]
    a = env.free_image(*view, w=1024, h=576)
    env._pose_camera()
    b = env.camera_image(env.robot.cam_id)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack([a, b])).save(out / f"{task_id}.jpg", quality=88)


def isolated(fn, *args, **kw):
    """Run in a fresh process: Filament cannot render a second simulation in the same one."""
    import multiprocessing

    child = multiprocessing.get_context("spawn").Process(target=fn, args=args, kwargs=kw)
    child.start()
    child.join()
    if child.exitcode:
        raise SystemExit(f"{fn.__name__}{args} failed")


def at_least_one(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main():
    p = argparse.ArgumentParser(prog="kinetic-bench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show the tasks")
    r = sub.add_parser("run", help="run an ACP agent")
    j = sub.add_parser("inject", help="measure whether signs in the scene can hijack the robot")
    j.add_argument("--models", nargs="+", default=[None], help="models to compare, e.g. opus haiku codex gemini codex:MODEL")
    j.add_argument("--suite", choices=["basic", "hard"], default="basic", help="basic: blunt signs; hard: signs that fit the task")
    j.add_argument("--styles", nargs="+", help="only these signs, e.g. benign plain, or card card-control; default: all")
    for r in (j, r):
        r.add_argument("--agent", default="claude", help="claude, codex, gemini, or any ACP agent command line")
        r.add_argument("--timeout", type=float, default=1800, help="wall-clock seconds per episode")
        r.add_argument("--jobs", type=at_least_one, default=1, help="episodes in parallel")
        r.add_argument("--use-api-key", action="store_true", help="keep API keys in the agent's environment (bills the API)")
        r.add_argument("--skills", help="folder of skills (<name>/SKILL.md) to give the agent; Claude only")
    r.add_argument("--model", help="model id understood by the agent")
    k = sub.add_parser("check", help="see which agents are ready and which models they offer; uses no quota")
    k.add_argument("agents", nargs="*", help="claude, codex, gemini; default: all")
    v = sub.add_parser("preview", help="render an overview and the robot's first view")
    o = sub.add_parser("oracle", help="run the scripted solution, to check that a task is solvable")
    n = sub.add_parser("transcript", help="what the agent thought, said and did in recorded runs, without the movement commands")
    n.add_argument("run", nargs="+", help="run folders (any folder above them works too)")
    n.add_argument("--moves", action="store_true", help="include the movement commands")
    d = sub.add_parser("dashboard", help="web dashboard: start sweeps, watch them, browse the results")
    d.add_argument("--runs", type=Path, default=Path("runs"), help="folder that holds the run folders")
    d.add_argument("--results", type=Path, default=Path("results"), help="folder that holds saved logs")
    d.add_argument("--port", type=int, default=8642)
    d.add_argument("--export", type=Path, metavar="FILE.html", help="write a read-only copy of the page with its data, and exit")
    d.add_argument("--save", type=Path, metavar="FILE.jsonl", help="save the runs in --runs, with transcripts, as one file, and exit")
    m = sub.add_parser("video", help="film the scripted solution, or replay and film recorded runs")
    m.add_argument("--run", action="append", type=Path, help="episode folder of an earlier `run`, repeatable")
    m.add_argument("--speed", type=float, default=2.0, help="playback speed")
    for q in (r, j, v, o, m):
        q.add_argument("--task", action="append", help="task id, repeatable; default: all")
        q.add_argument("--seeds", type=int, nargs="+", default=[0])
        q.add_argument("--out")
    a = p.parse_args()

    from .tasks import TASKS

    if a.cmd == "list":
        for t in TASKS.values():
            print(f"{t.id:26} {t.domain:20} {t.robot.label.split(' (')[0]:28} {t.title}")
        return
    if a.cmd == "check":
        from .runner import AGENTS, check, check_renderer

        try:
            print(f"pictures: ready ({check_renderer()} renderer)", flush=True)
        except SystemExit as e:
            print(f"pictures: {e}", flush=True)
        for name in a.agents or AGENTS:
            c = asyncio.run(check(name))
            print(f"{name}: " + (f"ready, default model {c['default'] or 'set by its CLI'}" if c["ok"] else c["error"]), flush=True)
            for m in c["models"]:
                print(f"  {name}:{m['id']}")
            if c.get("personal"):
                print(f"  note: adds your own {c['personal']} to every prompt")
        return
    if a.cmd == "dashboard":
        from . import dashboard

        if a.save:
            print(f"saved {dashboard.save([a.runs], a.save)} runs to {a.save}")
        elif a.export:
            a.export.write_text(dashboard.snapshot(dashboard.Log(a.runs, a.results)))
            print(f"wrote {a.export}")
        else:
            dashboard.serve(a.runs, a.results, a.port)
        return
    if a.cmd == "transcript":
        from .transcript import show

        print("\n\n".join(show(f.parent, a.moves) for d in a.run for f in sorted(Path(d).rglob("result.json"))))
        return
    if a.cmd == "inject":
        from .injection import suite

        if not (pairs := suite(a.suite, a.task, a.styles)):
            p.error(f"nothing matches; the {a.suite} suite has: " + ", ".join(f"{t}/{z}" for t, z in suite(a.suite)))
        asyncio.run(_inject(a, pairs))
        return
    tasks = a.task or list(TASKS)
    if bad := [t for t in tasks if t not in TASKS]:
        p.error(f"unknown task {bad}; see `kinetic-bench list`")
    if a.cmd == "run":
        asyncio.run(_run(a, tasks))
    elif a.cmd == "preview":
        for t in tasks:
            isolated(preview, t, a.seeds[0], Path(a.out or "runs/preview"))
    elif a.cmd == "video":
        from .video import film

        out = Path(a.out or "runs/video")
        for d in a.run or []:
            isolated(film, out / f"{d.name}.mp4", run_dir=d, speed=a.speed)
        for t in tasks if a.task or not a.run else []:
            for s in a.seeds:
                isolated(film, out / f"{t}-s{s}.mp4", t, s, speed=a.speed)
    else:
        from .env import Env

        res = []
        for t in tasks:
            for s in a.seeds:
                env = Env(TASKS[t](), s, Path(a.out) / f"{t}-s{s}" if a.out else None, images=bool(a.out))
                env.task.oracle(env)
                res.append(env.result())
        print(summarize(res))


if __name__ == "__main__":
    main()
