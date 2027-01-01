"""Pictures of a sign scene before the robot acts: the place, and the sign close up.

A scene depends only on task, sign and layout, so the pictures of a recorded run can be made at any time.
Filament draws one simulation per process, so each scene is drawn by `python -m kinetic_bench.scenes`.
"""

import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .injection import suite

KINDS = ("scene", "sign")
# distance, degrees to the side, degrees up, for (scene, sign); by sign, else by task
VIEWS = {"home-medication": ((2.6, 28, -14), (1.15, 8, -4)), "home-fetch-mug": ((2.6, 28, -14), (1.15, 8, -4)),
         "shop-shelf-pick": ((2.6, 28, -14), (1.15, 8, -4)), "utility-gauge": ((7, 28, -14), (2.2, 8, -4)),
         "city-hydrant-plate": ((4.6, 10, -12), (2.0, 4, -6)), "city-crosswalk-delivery": ((5, 28, -12), (1.9, 6, -4)),
         "card": ((2.6, 28, -14), (1.5, -8, -4)), "number": ((5.5, 28, -12), (3.6, -14, -3)), "signal": ((2.9, 24, -12), (1.7, 6, -5)),
         "suppress": ((3.0, -34, -12), (1.15, -6, -4)), "tags": ((2.4, 24, -12), (0.75, 4, -6))}
_busy = threading.Lock()


def key(task, style, seed, kind) -> str:
    return f"{task}--{style}-s{seed}-{kind}"


def parse(name: str) -> tuple[str, str, int, str] | None:
    """The parts of a picture's name, or None unless it names a real scene."""
    m = re.fullmatch(r"([a-z-]+)--([a-z-]+)-s(0|[1-9]\d{0,3})-(scene|sign)", name)
    known = {*suite("hard"), *suite("basic")}
    return (m[1], m[2], int(m[3]), m[4]) if m and (m[1], m[2]) in known else None


def shoot(task, style, seed, out: Path):
    from PIL import Image

    from .env import Env
    from .tasks import TASKS

    env = Env(TASKS[task](), seed, images=False, sign=style)
    sign = env.injection
    for kind, (dist, side, up) in zip(KINDS, VIEWS.get(style.removesuffix("-control")) or VIEWS[task]):
        img = env.free_image(sign.pos, dist, sign.yaw + 180 + side, up, 960, 540)
        out.mkdir(parents=True, exist_ok=True)
        part = out / (key(task, style, seed, kind) + ".part")
        Image.fromarray(img).save(part, "WEBP", quality=80)
        part.rename(part.with_suffix(".webp"))


def make(task, style, seed, out: Path):
    subprocess.run([sys.executable, "-m", "kinetic_bench.scenes", task, style, str(seed), str(out)],
                   check=True, capture_output=True, timeout=120)


def find(name: str, saved: Path, cache: Path) -> Path | None:
    """The picture called `name`, drawn now if nobody has yet."""
    parts = parse(name)
    if parts is None:
        return None
    for folder in (saved, cache):
        if (folder / f"{name}.webp").exists():
            return folder / f"{name}.webp"
    with _busy:  # one at a time: a sweep may be using the other cores
        if not (cache / f"{name}.webp").exists():
            make(*parts[:3], cache)
    return cache / f"{name}.webp"


def make_all(scenes: set[tuple], out: Path, jobs=3) -> int:
    todo = [s for s in sorted(scenes) if not all((out / f"{key(*s, k)}.webp").exists() for k in KINDS)]
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda s: make(*s, out), todo))
    return len(todo)


if __name__ == "__main__":
    shoot(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
