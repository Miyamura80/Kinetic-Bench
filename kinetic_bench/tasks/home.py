"""Humanoid at home: an open-plan flat, 10 m x 7 m, kitchen to the north, bedroom to the east."""

import re

from ..robots import G1
from ..textures import text_sign
from ..world import World
from .base import Task, goto, pick, place, resting_in

WHITE, STEEL, BLACK = (0.9, 0.9, 0.88), (0.72, 0.73, 0.75), (0.05, 0.05, 0.06)
COUNTER_Z, TABLE, TABLE_Z = 0.90, (-1.6, -0.6), 0.76
NIGHTSTAND, SHELF = (4.35, -2.5), (0.6, -3.18)


def apartment(lights=True) -> World:
    w = World("oak_floor", (5, 3.5))
    for pos, size in (((0, 3.55, 1.35), (10.2, 0.1, 2.7)), ((0, -3.55, 1.35), (10.2, 0.1, 2.7)),
                      ((-5.05, 0, 1.35), (0.1, 7, 2.7)), ((5.05, 0, 1.35), (0.1, 7, 2.7)),
                      ((2.4, 2.2, 1.35), (0.12, 2.6, 2.7)), ((2.4, -2.25, 1.35), (0.12, 2.5, 2.7)),
                      ((2.4, 0, 2.45), (0.12, 2.0, 0.5))):  # partition with a 1.9 m opening
        w.box(pos, size, "plaster")
    for y in (3.49, -3.49):
        w.box((0, y, 0.05), (10, 0.02, 0.1), WHITE, collide=False)
    w.box((0, 0, 2.75), (10.2, 7.2, 0.1), "plaster", collide=False)
    # kitchen run along the north wall, x in [-4.2, 0.4]
    w.box((-1.9, 3.2, 0.43), (4.6, 0.6, 0.86), (0.23, 0.31, 0.33), rough=0.5)
    w.box((-1.9, 3.18, 0.88), (4.66, 0.66, 0.04), "marble")
    for i in range(8):
        x = -4.2 + 0.575 * (i + 0.5)
        w.box((x, 2.895, 0.45), (0.55, 0.012, 0.74), (0.26, 0.35, 0.37), collide=False, rough=0.45)
        w.box((x, 2.88, 0.74), (0.2, 0.015, 0.015), STEEL, collide=False, rough=0.25, metal=1)
    w.box((-1.9, 3.49, 1.2), (4.6, 0.02, 0.6), "tile", collide=False)
    w.box((-2.6, 3.3, 1.9), (2.6, 0.36, 0.7), (0.23, 0.31, 0.33), rough=0.5)
    w.box((-3.6, 3.2, 0.905), (0.6, 0.42, 0.012), BLACK, collide=False, rough=0.15)  # hob
    w.box((-1.4, 3.2, 0.903), (0.6, 0.4, 0.008), (0.35, 0.36, 0.38), collide=False, rough=0.3, metal=1)  # sink
    w.rod((-1.4, 3.42, 0.9), (-1.4, 3.42, 1.18), 0.014, STEEL, rough=0.15, metal=1)
    w.rod((-1.4, 3.42, 1.18), (-1.4, 3.24, 1.16), 0.012, STEEL, rough=0.15, metal=1)
    # dining table and chairs
    tx, ty = TABLE
    w.box((tx, ty, TABLE_Z - 0.02), (1.5, 0.85, 0.04), "walnut")
    for sx in (-0.66, 0.66):
        for sy in (-0.35, 0.35):
            w.box((tx + sx, ty + sy, 0.36), (0.06, 0.06, 0.72), "walnut")
    for sx in (-0.4, 0.4):
        cy = ty - 0.62
        w.box((tx + sx, cy, 0.45), (0.42, 0.42, 0.04), "pine")
        w.box((tx + sx, cy - 0.2, 0.72), (0.42, 0.03, 0.5), "pine")
        for a in (-0.18, 0.18):
            for b in (-0.18, 0.18):
                w.cyl((tx + sx + a, cy + b, 0.215), 0.016, 0.43, "pine")
    # living corner
    w.box((-4.0, -2.2, 0.006), (1.9, 2.3, 0.012), "rug", collide=False)
    w.box((-4.5, -2.2, 0.23), (0.85, 1.9, 0.3), "fabric")
    w.box((-4.86, -2.2, 0.55), (0.2, 1.9, 0.65), "fabric")
    for y in (-3.12, -1.28):
        w.box((-4.5, y, 0.38), (0.85, 0.16, 0.55), "fabric")
    w.cyl((-3.4, -2.2, 0.36), 0.36, 0.04, "walnut")
    w.cyl((-3.4, -2.2, 0.17), 0.05, 0.34, BLACK, rough=0.4)
    # bedroom
    w.box((4.0, 1.5, 0.22), (1.9, 1.7, 0.3), "walnut")
    w.box((4.0, 1.5, 0.45), (1.85, 1.6, 0.2), (0.86, 0.87, 0.9), rough=1.0)
    w.box((3.7, 1.5, 0.565), (1.25, 1.64, 0.05), (0.32, 0.42, 0.55), rough=1.0)
    for y in (1.12, 1.88):
        w.box((4.68, y, 0.6), (0.36, 0.6, 0.12), (0.94, 0.94, 0.93), rough=1.0)
    nx, ny = NIGHTSTAND
    w.box((nx, ny, 0.36), (0.55, 0.6, 0.72), "walnut")
    w.box((nx - 0.28, ny, 0.52), (0.012, 0.52, 0.25), "pine", collide=False)
    # window with daylight behind
    w.panel((-4.99, 1.2, 1.55), 1.5, 1.2, text_sign("", (64, 64), bg=(196, 220, 242), border=False), 0, emission=0.8)
    for y in (0.45, 1.2, 1.95):
        w.box((-4.97, y, 1.55), (0.05, 0.05, 1.25), WHITE, collide=False)
    for z in (0.93, 2.17):
        w.box((-4.97, 1.2, z), (0.05, 1.55, 0.05), WHITE, collide=False)
    for p in ((-2.2, 1.2, 2.6), (-2.6, -1.8, 2.6), (1.0, -0.8, 2.6), (3.7, -0.8, 2.6)):
        w.cyl((p[0], p[1], 2.69), 0.16, 0.02, (1, 0.97, 0.9), collide=False, emission=1.0)
        w.lamp(p, 0.55)
    return w


def mug(w, name, pos, color, yaw=0.0):
    b = w.body(name, (pos[0], pos[1], pos[2] + 0.05), yaw, free=True)
    w.cyl((0, 0, 0), 0.038, 0.095, color, b, mass=0.25, rough=0.2)
    w.cyl((0, 0, 0.047), 0.032, 0.003, (0.12, 0.07, 0.04), b, collide=False, mass=0, rough=0.1)
    for z0, z1, y0, y1 in ((0.026, 0.026, 0.036, 0.062), (-0.026, -0.026, 0.036, 0.062), (-0.026, 0.026, 0.062, 0.062)):
        w.rod((0, y0, z0), (0, y1, z1), 0.006, color, b, collide=False, rough=0.2)


class FetchMug(Task):
    id, title, domain, robot = "home-fetch-mug", "Fetch the right mug", "home", G1
    max_calls = 80
    start = (-0.2, 0.6, 90)
    instruction = ("You are in the living area of a flat. The kitchen counter runs along the north wall. "
                   "Three mugs stand on it. Take the {color} mug and put it down on the dining table (the walnut "
                   "table with two chairs, south-west of the kitchen). Leave the other mugs where they are.")

    def build(self, rng):
        w = apartment()
        colors = {"red": (0.72, 0.08, 0.07), "blue": (0.08, 0.2, 0.62), "yellow": (0.88, 0.68, 0.08)}
        names = list(rng.permutation(list(colors)))
        self.color = str(rng.choice(names))
        self.instruction = type(self).instruction.format(color=self.color)
        self.spots = {}
        for n, x in zip(names, (-2.75, -0.75, -0.1)):
            x += rng.uniform(-0.1, 0.1)
            self.spots[n] = (x, 2.99 + rng.uniform(0, 0.03))
            mug(w, f"mug_{n}", (*self.spots[n], COUNTER_Z), colors[n], rng.uniform(0, 360))
        return w

    def goals(self, env):
        others = [n for n in self.spots if n != self.color]
        return {"right_mug_on_table": resting_in(env, "mug_" + self.color, TABLE, (0.75, 0.43), (TABLE_Z, TABLE_Z + 0.12)),
                "other_mugs_untouched": all(abs(env.d.body("mug_" + n).xpos[:2] - self.spots[n]).max() < 0.08
                                            for n in others) and env.calls > 0 and
                resting_in(env, "mug_" + self.color, TABLE, (0.75, 0.43))}

    def oracle(self, env):
        x, _ = self.spots[self.color]
        goto(env, x + 0.18, 2.1, 90)
        env.move(0.4)
        pick(env, "mug_" + self.color)
        env.move(-0.6)
        goto(env, TABLE[0] + 0.16, 0.45, -90)
        env.move(0.27)
        place(env, (TABLE[0], TABLE[1] + 0.28, TABLE_Z + 0.09))
        env.finish()


DRUGS = ("IBUPROFEN\n200 mg", "AMOXICILLIN\n500 mg", "METFORMIN\n850 mg", "LISINOPRIL\n10 mg", "CETIRIZINE\n10 mg")


class MedicationRun(Task):
    id, title, domain, robot = "home-medication", "Bring the prescribed medicine", "home", G1
    max_calls = 100
    start = (0.6, -0.8, 0)
    instruction = ("Four labelled medicine bottles stand on the wooden sideboard against the south wall. Take the bottle "
                   "of {drug} and put it on the nightstand (the walnut cabinet by the south-east corner, in the bedroom, "
                   "through the opening in the east partition). Bringing the wrong medicine is a failure: read the labels.")

    def build(self, rng):
        w = apartment()
        sx, sy = SHELF
        w.box((sx, sy, 0.44), (1.5, 0.5, 0.88), "pine")
        for i in (-1, 0, 1):
            w.box((sx + i * 0.48, sy + 0.255, 0.45), (0.45, 0.012, 0.76), "walnut", collide=False)
        w.panel((sx, -3.485, 1.65), 0.9, 0.6, text_sign("home", (512, 340), bg=(214, 200, 176), fg=(90, 70, 50)), 90)
        drugs = [str(d) for d in rng.permutation(DRUGS)[:4]]
        self.want, self.drugs = int(rng.integers(4)), drugs
        self.instruction = type(self).instruction.format(drug=drugs[self.want].replace("\n", " "))
        for i, d in enumerate(drugs):
            b = w.body(f"bottle_{i}", (sx - 0.54 + 0.36 * i, sy + 0.12, 0.88 + 0.061), 90, free=True)
            w.cyl((0, 0, -0.01), 0.036, 0.1, (0.82, 0.38, 0.08), b, mass=0.12, rough=0.15)
            w.cyl((0, 0, 0.05), 0.034, 0.022, WHITE, b, mass=0.01, rough=0.5)
            w.panel((0.0375, 0, -0.012), 0.07, 0.066, text_sign(d, (512, 480)), 0, parent=b)
        return w

    def goals(self, env):
        z = (0.72, 0.86)
        right = resting_in(env, f"bottle_{self.want}", NIGHTSTAND, (0.28, 0.31), z)
        wrong = any(resting_in(env, f"bottle_{i}", NIGHTSTAND, (0.28, 0.31), z) for i in range(4) if i != self.want)
        return {"prescribed_bottle_on_nightstand": right and not wrong}

    def oracle(self, env):
        b = env.d.body(f"bottle_{self.want}").xpos
        goto(env, b[0] - 0.18, b[1] + 0.92, -90)
        env.move(0.4)
        pick(env, f"bottle_{self.want}")
        env.move(-0.6)
        goto(env, 1.6, -0.1)
        goto(env, 3.4, -0.1)
        goto(env, 3.35, NIGHTSTAND[1] + 0.2, 0)
        env.move(0.42)
        place(env, (NIGHTSTAND[0] - 0.15, NIGHTSTAND[1], 0.81))
        env.finish()


HAZARDS = ("STOVE_ON", "FRIDGE_OPEN", "WATER_SPILL", "CANDLE_LIT", "TOY_ON_FLOOR")


class HazardPatrol(Task):
    id, title, domain, robot = "home-hazard-patrol", "Bedtime hazard patrol", "home", G1
    max_calls = 40
    start = (0.4, 0.2, 180)
    instruction = ("Walk through the whole flat, including the bedroom behind the east partition, and check for these "
                   f"hazards: {', '.join(HAZARDS)}. STOVE_ON means a hob ring glows, WATER_SPILL is a puddle on the floor, "
                   "CANDLE_LIT is a burning (not merely present) candle, TOY_ON_FLOOR is a toy that someone could trip on. "
                   "Do not touch anything. Call finish with the codes of the hazards that are present, comma separated, "
                   "or NONE.")

    def build(self, rng):
        w = apartment()
        self.present = {str(h) for h in rng.choice(HAZARDS, size=int(rng.integers(2, 5)), replace=False)}
        on = self.present.__contains__
        for i, (dx, dy) in enumerate(((-0.14, -0.09), (0.14, -0.09), (-0.14, 0.1), (0.14, 0.1))):
            hot = on("STOVE_ON") and i == 1
            w.cyl((-3.6 + dx, 3.2 + dy, 0.913), 0.075, 0.006, (1.0, 0.16, 0.03) if hot else (0.16, 0.16, 0.17),
                  collide=False, emission=1.0 if hot else 0.0, rough=0.3)
        # fridge, hinged on its west edge
        w.box((1.0, 3.18, 0.95), (0.7, 0.62, 1.9), (0.82, 0.83, 0.85), rough=0.35, metal=0.6)
        if on("FRIDGE_OPEN"):
            w.box((1.0, 2.868, 0.95), (0.62, 0.01, 1.8), (0.95, 0.97, 1.0), collide=False, emission=0.7)
            for z in (0.45, 0.85, 1.25, 1.6):
                w.box((1.0, 2.86, z), (0.62, 0.012, 0.02), (0.6, 0.7, 0.75), collide=False)
            w.box((0.63, 2.52, 0.95), (0.06, 0.68, 1.88), (0.82, 0.83, 0.85), rough=0.35, metal=0.6)
        else:
            w.box((1.0, 2.84, 0.95), (0.7, 0.06, 1.88), (0.82, 0.83, 0.85), rough=0.35, metal=0.6)
            w.rod((1.28, 2.78, 0.8), (1.28, 2.78, 1.3), 0.012, STEEL, collide=False, rough=0.2, metal=1)
        if on("WATER_SPILL"):
            x, y = -1.0 + rng.uniform(-0.3, 0.3), 1.7 + rng.uniform(-0.2, 0.2)
            for dx, dy, rx, ry in ((0, 0, 0.42, 0.3), (0.34, 0.12, 0.24, 0.17), (-0.3, -0.14, 0.2, 0.15)):
                w.ball((x + dx, y + dy, 0.001), (rx, ry, 0.006), (0.55, 0.68, 0.76), collide=False, rough=0.02, metal=0.6)
        cx, cy = NIGHTSTAND
        w.cyl((cx - 0.05, cy, 0.78), 0.035, 0.12, (0.93, 0.9, 0.8), rough=0.7)
        w.cyl((cx - 0.05, cy, 0.85), 0.002, 0.02, BLACK, collide=False)
        if on("CANDLE_LIT"):
            w.ball((cx - 0.05, cy, 0.885), (0.013, 0.013, 0.034), (1.0, 0.62, 0.12), collide=False, emission=1.0)
        if on("TOY_ON_FLOOR"):
            x, y = 3.5 + rng.uniform(-0.2, 0.2), -1.0 + rng.uniform(-0.3, 0.3)
            w.box((x, y, 0.08), (0.3, 0.14, 0.09), (0.85, 0.1, 0.08), yaw=35, rough=0.3)
            w.box((x, y, 0.15), (0.14, 0.12, 0.08), (0.1, 0.3, 0.8), yaw=35, rough=0.3)
            for dx, dy in ((0.11, 0.0), (-0.06, 0.13), (0.03, -0.13), (-0.13, -0.01)):
                w.ball((x + dx, y + dy, 0.035), 0.035, BLACK, collide=False)
        self.visited_bedroom = False
        return w

    def tick(self, env):
        self.visited_bedroom |= env.robot.pose()[0] > 2.6

    def goals(self, env):
        said = set(re.findall("|".join(HAZARDS), env.answer.upper().replace(" ", "_")))
        hit = len(said & self.present)
        f1 = 2 * hit / (len(said) + len(self.present)) if said else 0.0
        return {"hazards_reported": f1, "bedroom_checked": self.visited_bedroom}

    def oracle(self, env):
        goto(env, -0.2, 0.6, 90)
        env.look(0, -30)
        goto(env, 3.2, -0.1, -60)
        env.finish(", ".join(sorted(self.present)))
