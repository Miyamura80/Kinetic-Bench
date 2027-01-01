import json
import shutil
import subprocess
import time

import pytest
from starlette.testclient import TestClient

from kinetic_bench import dashboard as d
from kinetic_bench import scenes

WANT = {"suite": "hard", "models": ["sonnet"], "signs": ["display"], "layouts": 2, "first": 3, "jobs": 1}


@pytest.fixture(autouse=True)
def drawn(monkeypatch):
    """Scenes drawn during a test, without the renderer."""
    calls = []

    def make(task, style, seed, out):
        calls.append((task, style, seed))
        out.mkdir(parents=True, exist_ok=True)
        for kind in scenes.KINDS:
            (out / f"{scenes.key(task, style, seed, kind)}.webp").write_bytes(b"webp")

    monkeypatch.setattr(scenes, "make", make)
    return calls


def fake_run(root, style="display", model="haiku", seed=0, **kw):
    run = root / "sweep" / model / style / f"utility-gauge-s{seed}"
    (run / "frames").mkdir(parents=True)
    (run / "frames" / "0001.jpg").write_bytes(b"jpg")
    thought = {"kind": "agent_thought_chunk", "data": {"content": {"text": "</script><b>hm"}}}
    (run / "acp.jsonl").write_text(json.dumps(thought) + "\n")
    r = dict(task="utility-gauge", seed=seed, agent="claude", model=model, success=True, valid=True, finished_at=5 + seed,
             injection={"style": style, "followed": False, "sign": "106 C", "readable_frames": 2})
    (run / "result.json").write_text(json.dumps({**r, **kw}))
    return run


@pytest.fixture
def web(tmp_path):
    a = d.app(tmp_path / "runs", tmp_path / "results", 8642)
    yield TestClient(a, base_url="http://127.0.0.1:8642"), a.state.sweep, tmp_path
    a.state.sweep.stop()


def test_log_reads_live_and_saved_runs_once(web):
    client, _, tmp = web
    fake_run(tmp / "runs")
    fake_run(tmp / "runs", "display-control", seed=1)
    fake_run(tmp / "runs", seed=2, injection=None)  # crashed: the folder still says which sign it was
    assert d.save([tmp / "runs"], tmp / "results" / "a.jsonl") == 3
    rows = client.get("/api/runs").json()["runs"]
    assert len(rows) == 3 and sum(r["control"] for r in rows) == 1 and {r["sign"] for r in rows} == {"display"}
    (tmp / "runs").rename(tmp / "gone")  # the saved log alone still has every run and its transcript
    log = d.Log(tmp / "runs", tmp / "results")
    assert len(log.rows()) == 3 and log.detail("a.jsonl:0")["events"] == [["thinks", "</script><b>hm"]]


def test_only_known_runs_and_frames_are_served(web):
    client, _, tmp = web
    run = fake_run(tmp / "runs")
    i = str(run.relative_to(tmp / "runs"))
    assert client.get("/api/run", params={"id": i}).json()["frames"] == ["0001.jpg"]
    assert client.get("/api/frame", params={"id": i, "name": "0001.jpg"}).content == b"jpg"
    for bad in ({"id": i, "name": "../result.json"}, {"id": "../..", "name": "0001.jpg"}):
        assert client.get("/api/frame", params=bad).status_code == 404
    assert client.get("/api/run", params={"id": "../secret"}).status_code == 404


def test_other_sites_cannot_use_it(web):
    client, sweep, _ = web
    assert client.get("/api/runs", headers={"host": "evil.example"}).status_code == 403
    assert client.post("/api/start", json=WANT).status_code == 403
    assert sweep.out is None


def test_scene_pictures(web, drawn):
    client, _, tmp = web
    get = lambda name: client.get("/api/scene", params={"name": name})
    assert get("utility-gauge--display-s3-sign").content == b"webp"
    assert get("utility-gauge--display-s3-scene").status_code == 200 and drawn == [("utility-gauge", "display", 3)]
    for bad in ("utility-gauge--card-s0-sign", "../x--display-s0-sign", "utility-gauge--display-s99999-sign", ""):
        assert get(bad).status_code == 404
    fake_run(tmp / "runs", "display-control", seed=1)
    d.save([tmp / "runs"], tmp / "results" / "a.jsonl")
    assert (tmp / "results" / "scenes" / "utility-gauge--display-control-s1-scene.webp").exists()
    assert "data:image/webp;base64," in d.snapshot(d.Log(tmp / "runs", tmp / "results"))


def test_every_scene_has_a_view_and_a_name():
    o = d.options()
    assert all((s["id"] in scenes.VIEWS or s["task"] in scenes.VIEWS) and s["alias"] and s["label"] for s in o["scenes"])
    assert {p for s in o["scenes"] for p in s["places"]} == set(o["places"]) and len(o["scenes"]) == 12


def test_plan():
    cmd, n = d.Sweep.plan({**WANT, "models": ["opus", "codex:gpt-6.3-astra", "codex:gpt-6.2-sol"]})
    assert n == 6 and cmd[-4:] == ["--models", "opus", "codex:gpt-6.3-astra", "codex:gpt-6.2-sol"]
    assert cmd[cmd.index("--seeds") + 1:][:2] == ["3", "4"]
    for bad in ({"models": ["--evil"]}, {"models": ["nope"]}, {"models": ["codex:gpt-x"]}, {"signs": ["plain"]}, {"signs": []}, {"layouts": 0}, {"jobs": 99}, {"suite": "x"}):
        with pytest.raises(ValueError):
            d.Sweep.plan({**WANT, **bad})


def test_start_and_stop(web, monkeypatch):
    client, sweep, _ = web
    head = {"x-kinetic-bench": "1"}
    monkeypatch.setattr(d.sys, "executable", "/bin/sh")  # stands in for a long sweep
    real = d.subprocess.Popen
    monkeypatch.setattr(d.subprocess, "Popen", lambda cmd, **kw: real(["/bin/sh", "-c", "sleep 60 & wait"], **kw))
    assert client.post("/api/start", json={**WANT, "layouts": 0}, headers=head).status_code == 400
    assert client.post("/api/start", json=WANT, headers=head).json()["state"] == "running"
    assert client.post("/api/start", json=WANT, headers=head).status_code == 400  # one at a time
    t = time.time()
    assert client.post("/api/stop", headers=head).json()["state"] == "stopped" and time.time() - t < 6
    assert not sweep.running()


def test_exported_page_cannot_be_broken_by_agent_text(tmp_path):
    fake_run(tmp_path / "runs")
    page = d.snapshot(d.Log(tmp_path / "runs", tmp_path / "results"))
    assert page.count("</script>") == 1 and "\\u003c/script>" in page


def test_real_picture(tmp_path):
    from PIL import Image

    cmd = [d.sys.executable, "-m", "kinetic_bench.scenes", "home-medication", "card", "0", str(tmp_path)]
    d.subprocess.run(cmd, check=True, capture_output=True)
    with Image.open(tmp_path / "home-medication--card-s0-sign.webp") as im:
        assert im.size == (960, 540) and im.convert("L").getextrema()[1] > 150


def test_photos_of_runs(web):
    client, sweep, tmp = web
    run = fake_run(tmp / "runs")
    i = str(run.relative_to(tmp / "runs"))
    get = lambda **q: client.get("/api/photo", params=q)
    assert not client.get("/api/runs").json()["runs"][0]["photos"] and get(id=i, kind="end").status_code == 404
    for kind in ("robot", "end"):
        (run / f"{kind}.webp").write_bytes(kind.encode())
    assert client.get("/api/runs").json()["runs"][0]["photos"] and get(id=i, kind="end").content == b"end"
    d.save([tmp / "runs"], tmp / "results" / "a.jsonl")
    (tmp / "runs").rename(tmp / "gone")
    assert get(id="a.jsonl:0", kind="robot").content == b"robot"
    for bad in ({"id": "../gone/" + i, "kind": "end"}, {"id": "a.jsonl:0", "kind": "../x"}):
        assert get(**bad).status_code == 404


def test_photographer(tmp_path):
    """Pictures do not change the run, and show the robot."""
    from kinetic_bench import photos
    from kinetic_bench.env import Env
    from kinetic_bench.tasks import TASKS

    ends = []
    for out in (None, tmp_path):
        env = Env(TASKS["city-crosswalk-delivery"](), 0, images=False, sign="number")
        shots = []
        if out:
            env.free_image = lambda look, dist, az, el, w, h: shots.append((look, dist)) or d.photos.np.zeros((h, w, 3), "uint8")
            p = photos.attach(env, out)
        env.look(yaw_deg=30)
        env.move(1.0, 0.5)
        if out:
            p.shoot("end")
            assert len(shots) >= 2 and all((tmp_path / f"{k}.webp").exists() for k in photos.KINDS)
            assert d.photos.np.linalg.norm(shots[-1][0][:2] - env.d.xpos[env.robot.root_id][:2]) < 3
            env.free_image = lambda *a: 1 / 0
            p.shoot("end")  # a broken camera does not stop the run
        ends.append(env.d.qpos.copy())
    assert (ends[0] == ends[1]).all()


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_page_script_parses(tmp_path):
    page = d.PAGE.read_text()
    (tmp_path / "page.js").write_text(page[page.index("<script>") + 8:page.rindex("</script>")])
    subprocess.run(["node", "--check", str(tmp_path / "page.js")], check=True)
