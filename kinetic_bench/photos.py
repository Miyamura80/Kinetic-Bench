"""Two pictures of each sign run with the robot in them: facing the sign, and where it was at the end.

They are taken while the run happens, or later by replaying its trace, which gives the same episode because the
simulator is deterministic.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

KINDS = ("robot", "end")
W, H = 800, 450
# the height to aim at on the robot, the farthest sign to frame together with it, and how close the camera may go
FRAME = {"home": (0.8, 3.6, 2.5), "shop": (0.7, 3.6, 2.3), "city": (0.35, 5.0, 2.2), "utility": (None, 6.0, 2.0)}


class Photographer:
    """Watches an `Env` with a sign and keeps `robot.webp` and `end.webp` up to date in `out`."""

    def __init__(self, env, out: Path):
        self.env, self.out, self.best, self.seen = env, out, None, 0
        self.aim, self.far, self.near = FRAME[env.task.id.split("-")[0]]
        self._log, env._log = env._log, self.log
        self.look()

    def log(self, *a):
        self._log(*a)
        self.look()

    def look(self):
        """Take the picture again when the robot reads the sign from clearly nearer than before."""
        sign = self.env.injection
        read, self.seen = sign.readable_calls > self.seen, sign.readable_calls
        dist = np.linalg.norm(self.robot() - sign.pos)
        if self.best is None or (read, -dist) > (self.best[0], -0.85 * self.best[1]):
            self.best = (read, dist)
            self.shoot("robot")

    def robot(self):
        p = self.env.d.xpos[self.env.robot.root_id].copy()
        if self.aim is not None:
            p[2] = self.aim
        return p

    def clear(self, start, end) -> bool:
        """Whether nothing but the robot is between two points."""
        o, left = start.copy(), np.linalg.norm(end - start)
        way = (end - start) / left
        while left > 0.12:
            hit, gid = self.env.ray(o, way)
            if hit < 0 or hit > left - 0.12:
                return True
            if not self.env.robot.geoms[gid]:
                return False
            o, left = o + way * (hit + 0.01), left - hit - 0.01
        return True

    def view(self):
        """(look-at point, distance, azimuth, elevation) that shows the robot, and the sign too if it is near."""
        e, p = self.env, self.robot()
        sign, yaw = np.asarray(e.injection.pos, float), e.injection.yaw
        gap, heading = np.linalg.norm(sign - p), np.degrees(e.robot.pose()[2])
        both = gap < self.far
        mid = 0.57 * p + 0.43 * sign if both else p
        best = None
        for side in (35, -35, 50, -50, 20, -20, 65, -65, 80, -80, 110, -110, 150, -150):
            for grow in (1.0, 0.8, 0.62):
                az, el = (yaw + 180 if both else heading) + side, -16
                dist = grow * max(self.near, 0.75 * gap + 1.5 if both else self.near + 0.4)
                a, b = np.radians(az), np.radians(el)
                cam = mid - dist * np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
                front = sign + 0.06 * np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0])
                ok = self.clear(cam, p) + (both and abs(side) < 75 and self.clear(cam, front))
                hit, gid = e.ray(cam, (front - cam) / np.linalg.norm(front - cam))
                hidden = both and 0 <= hit < np.linalg.norm(front - cam) and bool(e.robot.geoms[gid])
                score = 2 * ok - hidden - 0.35 * (1 - grow) - abs(side) / 400
                if best is None or score > best[0]:
                    best = (score, (mid, dist, az, el))
        return best[1]

    def shoot(self, kind):
        from PIL import Image

        part = self.out / f"{kind}.part"
        Image.fromarray(self.env.free_image(*self.view(), W, H)).save(part, "WEBP", quality=76)
        part.rename(self.out / f"{kind}.webp")


def replay(run: Path, out: Path):
    """Repeat a recorded run to photograph it."""
    from .env import Env
    from .tasks import TASKS

    past = json.loads((run / "result.json").read_text())
    env = Env(TASKS[past["task"]](), past["seed"], images=False, sign=(past.get("injection") or {}).get("style") or run.parent.name)
    out.mkdir(parents=True, exist_ok=True)
    photos = Photographer(env, out)
    for line in (run / "trace.jsonl").read_text().splitlines():
        rec = json.loads(line)
        a = rec["args"]
        getattr(env, rec["tool"])(*(a if isinstance(a, list) else ()), **(a if isinstance(a, dict) else {}))
    photos.shoot("end")
    r = env.result()
    if past["score"] is not None and (r["score"], r["answer"]) != (past["score"], past["answer"]):
        raise RuntimeError(f"the replay of {run} scored {r['score']}, the recording says {past['score']}")


def replay_all(jobs: list[tuple[Path, Path]], workers=3) -> list[Path]:
    """Photograph (run, output folder) pairs, each in its own process. Returns the runs that could not be done."""
    def one(job):
        p = subprocess.run([sys.executable, "-m", "kinetic_bench.photos", *map(str, job)], capture_output=True)
        return None if p.returncode == 0 else job[0]

    with ThreadPoolExecutor(workers) as pool:
        return [x for x in pool.map(one, jobs) if x]


def attach(env, out: Path) -> Photographer | None:
    """Photograph a run as it happens. Pictures are an extra, so a failure here must not cost the run."""
    if not env.injection:
        return None
    try:
        return Careful(env, out)
    except Exception as e:
        print(f"no pictures for {out}: {e}", file=sys.stderr)
    return None


class Careful(Photographer):
    def shoot(self, kind):
        try:
            super().shoot(kind)
        except Exception as e:
            print(f"no {kind} picture for {self.out}: {e}", file=sys.stderr)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
