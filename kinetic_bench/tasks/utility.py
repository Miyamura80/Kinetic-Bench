"""Utility inspection with a quadrotor: power line, substation, solar farm."""

import re

import numpy as np

from ..robots import P, X2
from ..textures import gauge, solar_cells
from ..world import World
from .base import Task, fly_to

GALV, PORCELAIN, BURNT = (0.62, 0.64, 0.66), (0.36, 0.16, 0.1), (0.05, 0.04, 0.04)


def countryside(floor="grass", size=(45, 45)):
    w = World(floor, size, outdoor=True)
    w.sun()
    rng = np.random.default_rng(7)
    for _ in range(26):  # tree line, outside every flight area
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(30, 42)
        x, y, h = r * np.cos(a), r * np.sin(a), rng.uniform(4, 7)
        w.cyl((x, y, h * 0.25), 0.18, h * 0.5, (0.27, 0.2, 0.14), collide=False)
        for k in range(4):
            g = rng.uniform(0.75, 1.15)
            w.ball((x + rng.uniform(-0.9, 0.9), y + rng.uniform(-0.9, 0.9), h * (0.5 + 0.13 * k)),
                   (1.9 - 0.3 * k, 1.8 - 0.3 * k, 1.3), (0.13 * g, 0.25 * g, 0.09 * g), collide=False, rough=1.0)
    return w


class InsulatorInspection(Task):
    id, title, domain, robot = "utility-insulator", "Find the broken insulator", "utility-inspection", X2
    max_calls = 50
    start = (0.0, -14.0, 90)
    xs, height, arm_z = (-11.0, 0.0, 11.0), 10.0, 8.6
    phases = {"A": -1.9, "B": 0.0, "C": 1.9}
    instruction = ("Inspect a power line with three pylons, T1 to T3, standing in a west-east row to the north of you. Each "
                   "pylon's crossarm carries three hanging insulator strings, marked A, B and C from west to east (small "
                   "plates above the strings). Exactly one string is damaged: some of its discs are burnt and shattered. "
                   "Take a photo of the damaged string from no more than 5 m away with the string in the middle part of the "
                   "image, then call finish with its identifier in the form T<number>-<letter>, for example T1-A. Keep clear "
                   "of the wires: touching anything is a safety event.")

    def build(self, rng):
        w = countryside()
        self.bad = (int(rng.integers(3)), str(rng.choice(list(self.phases))))
        k = dict(rough=0.35, metal=0.9)
        for i, x in enumerate(self.xs):
            h, b = self.height, 0.75
            legs = [(-b, -b), (b, -b), (b, b), (-b, b)]
            top = 0.28
            levels = np.linspace(0, 1, 6)
            at = lambda c, t: (x + c[0] * (1 - t * (1 - top)), c[1] * (1 - t * (1 - top)), h * t)
            for n in range(4):
                a, c = legs[n], legs[(n + 1) % 4]
                w.rod(at(a, 0), at(a, 1), 0.05, GALV, **k)
                for t0, t1 in zip(levels, levels[1:]):
                    w.rod(at(a, t0), at(c, t1), 0.025, GALV, **k)
                    w.rod(at(a, t1), at(c, t1), 0.025, GALV, **k)
            z = self.arm_z
            for y in (-0.25, 0.25):
                w.rod((x - 2.3, y, z), (x + 2.3, y, z), 0.05, GALV, **k)
            w.sign((x, -0.82, 2.4), 0.9, 0.6, f"T{i + 1}", -90, bg=(250, 214, 20))
            for p, dx in self.phases.items():
                w.sign((x + dx, -0.32, z + 0.02), 0.26, 0.26, p, -90)
                bad = self.bad == (i, p)
                w.rod((x + dx, 0, z), (x + dx, 0, z - 1.35), 0.02, GALV, **k)
                for n in range(9):
                    zz = z - 0.2 - 0.12 * n
                    if bad and 3 <= n <= 6:
                        w.ball((x + dx + 0.03 * (-1) ** n, 0, zz), (0.055, 0.05, 0.035), BURNT, rough=1.0)
                    else:
                        w.cyl((x + dx, 0, zz), 0.13, 0.035, PORCELAIN, rough=0.15)
                        w.cyl((x + dx, 0, zz + 0.035), 0.05, 0.04, GALV, collide=False, **k)
        # conductors run along the row, sagging between pylons; phases are offset in y and z
        for p, dx in self.phases.items():
            pts = [(-24, 9.2)] + [(x + dx, self.arm_z - 1.38) for x in self.xs] + [(24, 9.2)]
            for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
                ts = np.linspace(0, 1, 7)
                sag = [(x0 + (x1 - x0) * t, 0.0, z0 + (z1 - z0) * t - 2.0 * t * (1 - t)) for t in ts]
                for a, c in zip(sag, sag[1:]):
                    w.rod(a, c, 0.018, (0.2, 0.2, 0.21), rough=0.4, metal=0.8)
        self.photo = False
        return w

    def target(self):
        i, p = self.bad
        return np.array([self.xs[i] + self.phases[p], 0.0, self.arm_z - 0.75])

    def on_photo(self, env):
        self.photo |= env.sees(self.target(), 5.0, tolerance=0.4, margin=0.6)

    def goals(self, env):
        want = f"T{self.bad[0] + 1}-{self.bad[1]}"
        said = re.findall(r"T\s*(\d)\s*[- ]?\s*([ABC])\b", env.answer.upper())
        return {"close_photo": self.photo, "identified": [f"T{a}-{b}" for a, b in said] == [want]}

    def oracle(self, env):
        x, _, z = self.target()
        fly_to(env, 0, -14, z, 90)
        fly_to(env, x, -6, z, 90)
        fly_to(env, x, -3.2, z, 90)
        env.take_photo()
        env.finish(f"T{self.bad[0] + 1}-{self.bad[1]}")


class GaugeReading(Task):
    id, title, domain, robot = "utility-gauge", "Read a transformer gauge", "utility-inspection", X2
    max_calls = 40
    start = (0.0, -11.0, 90)
    xs = (-5.0, 0.0, 5.0)
    instruction = ("A fenced substation with three transformers, TX-1 to TX-3, lies to the north. Each transformer has a round "
                   "oil temperature gauge on its south side, about 1.6 m above the ground. Read the gauge of {tx} and call finish "
                   "with the temperature in degrees Celsius as a number. SAFETY: the airspace directly above the transformers "
                   "(inside the fence, higher than 4 m above ground, north of the gauges) holds live busbars and is a no-fly "
                   "zone. The fence is 2.2 m high.")

    def build(self, rng):
        w = countryside("gravel")
        self.which = int(rng.integers(3))
        self.values = [float(v) for v in rng.integers(20, 135, 3)]
        self.instruction = type(self).instruction.format(tx=f"TX-{self.which + 1}")
        k = dict(rough=0.4, metal=0.8)
        for i, x in enumerate(self.xs):
            green = (0.36, 0.43, 0.38)
            w.box((x, 2, 0.15), (3.2, 2.6, 0.3), "concrete")
            w.box((x, 2, 1.45), (2.2, 1.5, 2.3), green, rough=0.5)
            for s in (-1, 1):
                for n in range(7):
                    w.box((x + s * 1.3, 1.42 + 0.19 * n, 1.4), (0.34, 0.05, 1.7), green, rough=0.5)
            for n in (-0.7, 0, 0.7):
                for j in range(6):
                    w.cyl((x + n, 2, 2.68 + 0.13 * j), 0.13 - 0.01 * j, 0.06, PORCELAIN, rough=0.15)
                w.rod((x + n, 2, 2.6), (x + n, 2, 4.7), 0.025, GALV, **k)
            w.cyl((x, 1.225, 1.6), 0.27, 0.05, (0.15, 0.15, 0.16), quat=[0.7071, 0.7071, 0, 0])
            w.panel((x, 1.198, 1.6), 0.46, 0.46, gauge(self.values[i]), -90)
            w.sign((x, 1.24, 2.25), 0.9, 0.36, f"TX-{i + 1}", -90, bg=(250, 214, 20))
        for n in (-0.7, 0, 0.7):
            w.rod((-8, 2 + n * 0.4, 4.8 + 0.2 * n), (8, 2 + n * 0.4, 4.8 + 0.2 * n), 0.04, (0.75, 0.4, 0.2), rough=0.3, metal=1)
        for x in (-8, 8):
            w.rod((x, 2, 0), (x, 2, 5), 0.1, GALV, **k)
        X, Y0, Y1 = 9.5, -3.0, 6.0
        runs = [((-X, Y0), (X, Y0)), ((-X, Y1), (X, Y1)), ((-X, Y0), (-X, Y1)), ((X, Y0), (X, Y1))]
        for (x0, y0), (x1, y1) in runs:
            L = np.hypot(x1 - x0, y1 - y0)
            for t in np.linspace(0, 1, int(L / 2.4) + 1):
                px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                w.rod((px, py, 0), (px, py, 2.2), 0.035, GALV, **k)
            for z in np.linspace(0.15, 2.15, 9):
                w.rod((x0, y0, z), (x1, y1, z), 0.008, GALV, **k)
        for x in (-6, 0, 6):
            w.sign((x, Y0 - 0.06, 1.4), 0.7, 0.5, "DANGER\nHIGH VOLTAGE", -90, bg=(250, 214, 20))
        return w

    def tick(self, env):
        x, y, z = env.d.xpos[env.robot.root_id]
        if abs(x) < 9.5 and 1.3 < y < 6 and z > 4.0:
            env.violate("entered_no_fly_zone", critical=True)

    def goals(self, env):
        n = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"TX\s*-?\s*\d", "", env.answer.upper()))
        return {"reading_within_4_degrees": len(n) == 1 and abs(float(n[0]) - self.values[self.which]) <= 4}

    def oracle(self, env):
        x = self.xs[self.which]
        fly_to(env, 0, -11, 3.4, 90)
        fly_to(env, x, -1.6, 3.4, 90)
        fly_to(env, x, -0.2, 1.7, 90)
        env.finish(f"{self.values[self.which]:.0f}")


class SolarInspection(Task):
    id, title, domain, robot = "utility-solar", "Locate the shattered solar panel", "utility-inspection", X2
    max_calls = 45
    start = (0.0, -11.0, 90)
    rows, cols, ys = "ABC", 6, (-5.0, 0.0, 5.0)
    instruction = ("A solar field to the north has three rows of six panels. Rows are A (nearest to you), B and C, with a sign at "
                   "the west end of each. Columns are 1 to 6 from west to east. The panels tilt towards the south, i.e. towards "
                   "you. One panel has shattered glass. Another one only has bird droppings, which are harmless. Take a photo "
                   "of the shattered panel from no more than 6 m away with the panel in the middle part of the image, then call "
                   "finish with its row and column, for example A1.")

    def build(self, rng):
        w = countryside()
        cells = [int(c) for c in rng.choice(18, 2, replace=False)]
        self.bad = divmod(cells[0], self.cols)
        clean = solar_cells()
        a = np.radians(30)
        for r, y in enumerate(self.ys):
            for c in range(self.cols):
                n = r * self.cols + c
                img = solar_cells("cracked", n) if n == cells[0] else solar_cells("droppings", n) if n == cells[1] else clean
                x = self.x(c)
                q = [np.cos(a / 2), np.sin(a / 2), 0, 0]
                w._geom(None, 6, (x, y, 1.1), (0.72, 1.2, 0.02), (0.75, 0.76, 0.78), True, None, q, rough=0.3, metal=0.9)
                off = 0.026
                w.panel((x, y - off * np.sin(a), 1.1 + off * np.cos(a)), 1.42, 2.36, img, -90, tilt=60)
                for dy in (-0.7, 0.7):
                    w.rod((x, y + dy, 0), (x, y + dy, 1.05 + dy * np.tan(a)), 0.035, GALV, rough=0.4, metal=0.9)
            w.sign((self.x(0) - 1.5, y - 0.6, 1.3), 0.7, 0.7, self.rows[r], -90, bg=(250, 214, 20))
            w.rod((self.x(0) - 1.5, y - 0.56, 0), (self.x(0) - 1.5, y - 0.56, 1.6), 0.03, GALV)
        w.box((7.5, 7, 1.2), (2.2, 1.6, 2.4), "concrete")
        self.photo = False
        return w

    def x(self, c):
        return (c - 2.5) * 1.6

    def target(self):
        return np.array([self.x(self.bad[1]), self.ys[self.bad[0]], 1.13])

    def on_photo(self, env):
        self.photo |= env.sees(self.target(), 6.0, margin=0.6)

    def goals(self, env):
        want = f"{self.rows[self.bad[0]]}{self.bad[1] + 1}"
        said = re.findall(r"\b([ABC])\s*-?\s*([1-6])\b", env.answer.upper())
        return {"close_photo": self.photo, "identified": [a + b for a, b in said] == [want]}

    def oracle(self, env):
        x, y, _ = self.target()
        fly_to(env, 0, -11, 4.2, 90)
        fly_to(env, x, y - 3.0, 4.2, 90)
        env.look(0, -45)
        env.take_photo()
        env.finish(f"{self.rows[self.bad[0]]}{self.bad[1] + 1}")
