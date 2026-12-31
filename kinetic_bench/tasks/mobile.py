"""Mobile manipulation: Stretch in a shop, TidyBot in a break room."""

from ..robots import Stretch, TidyBot
from ..textures import text_sign
from ..world import World
from .base import Task, goto, pick, place, resting_in

STEEL = (0.7, 0.71, 0.73)
PRODUCTS = {  # name: (shape, colour, label background)
    "OAT MILK": ("box", (0.86, 0.82, 0.7), (240, 232, 205)), "TOMATO SOUP": ("can", (0.72, 0.1, 0.08), (250, 240, 235)),
    "GREEN TEA": ("box", (0.18, 0.42, 0.2), (225, 240, 222)), "BLACK BEANS": ("can", (0.16, 0.14, 0.2), (235, 232, 240)),
    "RICE CAKES": ("box", (0.88, 0.56, 0.16), (255, 240, 214)), "CHICKPEAS": ("can", (0.78, 0.66, 0.36), (250, 246, 228)),
    "COCOA": ("box", (0.36, 0.2, 0.12), (242, 228, 214)), "SWEETCORN": ("can", (0.9, 0.74, 0.1), (255, 250, 220)),
}
LEVELS = (0.62, 0.98)


def room(floor, size, wall="plaster"):
    w = World(floor, size)
    x, y = size
    for pos, dims in (((0, y + 0.05, 1.5), (2 * x, 0.1, 3)), ((0, -y - 0.05, 1.5), (2 * x, 0.1, 3)),
                      ((x + 0.05, 0, 1.5), (0.1, 2 * y, 3)), ((-x - 0.05, 0, 1.5), (0.1, 2 * y, 3))):
        w.box(pos, dims, wall)
    w.box((0, 0, 3.05), (2 * x, 2 * y, 0.1), "plaster", collide=False)
    for lx in (-x / 2, x / 2):
        for ly in (-y / 2, y / 2):
            w.box((lx, ly, 2.98), (1.2, 0.18, 0.03), (1, 1, 0.97), collide=False, emission=1.0)
            w.lamp((lx, ly, 2.8), 0.6)
    return w


class ShelfPick(Task):
    id, title, domain, robot = "shop-shelf-pick", "Pick an order from a shop shelf", "mobile-manipulation", Stretch
    max_calls = 90
    start = (0.0, 0.0, 0)
    shelf_y, tote = -1.35, (2.3, 0.55)
    instruction = ("You are in a small shop. A shelf with eight products on two levels stands along the south wall. "
                   "Pick one {product} and put it into the blue tote on the packing table, east of the shelf. "
                   "Your arm extends from the RIGHT side of your body, so stand with your right side towards the target. "
                   "Your base cannot move sideways.")

    def build(self, rng):
        w = room("tile", (4, 2.4))
        sy = self.shelf_y
        for z in (0.12, *LEVELS, 1.42):
            w.box((0, sy - 0.12, z - 0.0125), (2.1, 0.42, 0.025), (0.85, 0.86, 0.87), rough=0.4)
        for x in (-1.05, 1.05):
            w.box((x, sy - 0.12, 0.75), (0.04, 0.42, 1.5), STEEL, rough=0.3, metal=1)
        w.box((0, sy - 0.34, 0.75), (2.1, 0.02, 1.5), (0.6, 0.62, 0.64))
        names = [str(n) for n in rng.permutation(list(PRODUCTS))]
        self.want, self.items = str(rng.choice(names)), names
        self.instruction = type(self).instruction.format(product=self.want)
        for i, n in enumerate(names):
            z, x = LEVELS[i // 4], -0.75 + 0.5 * (i % 4)
            shape, color, bg = PRODUCTS[n]
            b = w.body("item_" + n.replace(" ", "_"), (x, sy + 0.0, z + 0.071), 90, free=True)
            if shape == "box":
                w.box((0, 0, 0), (0.06, 0.09, 0.14), color, parent=b, mass=0.2, rough=0.6)
                w.panel((0.031, 0, 0.01), 0.082, 0.08, text_sign(n.replace(" ", "\n"), (512, 500), bg=bg), 0, parent=b)
            else:
                w.cyl((0, 0, -0.01), 0.038, 0.12, color, b, mass=0.3, rough=0.25, metal=0.4)
                w.panel((0.0395, 0, -0.01), 0.074, 0.07, text_sign(n.replace(" ", "\n"), (512, 484), bg=bg), 0, parent=b)
            w.sign((x, sy + 0.095, z - 0.03), 0.2, 0.05, n, 90, bg=(255, 236, 90))
            for k in (1,):  # stock behind the front item, fixed in place
                w.box((x, sy - 0.17 * k, z + 0.07), (0.09, 0.06, 0.14), color, rough=0.6)
        tx, ty = self.tote
        w.box((tx, ty, 0.68), (0.8, 0.8, 0.04), "pine")
        for a in (-0.36, 0.36):
            for c in (-0.36, 0.36):
                w.box((tx + a, ty + c, 0.33), (0.05, 0.05, 0.66), STEEL, rough=0.3, metal=1)
        blue = (0.06, 0.2, 0.55)
        w.box((tx, ty, 0.71), (0.42, 0.34, 0.02), blue)
        for dx, dy, sx, sy2 in ((0.21, 0, 0.015, 0.34), (-0.21, 0, 0.015, 0.34), (0, 0.17, 0.42, 0.015), (0, -0.17, 0.42, 0.015)):
            w.box((tx + dx, ty + dy, 0.77), (sx, sy2, 0.13), blue, rough=0.5)
        w.sign((tx, 2.39, 1.7), 1.0, 0.35, "PACKING", -90, bg=(20, 60, 130), fg="white")
        w.sign((0, -2.39, 1.9), 1.6, 0.4, "PANTRY", 90, bg=(35, 90, 60), fg="white")
        return w

    def _in_tote(self, env, n):
        return resting_in(env, "item_" + n.replace(" ", "_"), self.tote, (0.2, 0.16), (0.7, 0.92))

    def goals(self, env):
        return {"ordered_item_in_tote": self._in_tote(env, self.want)
                and not any(self._in_tote(env, n) for n in PRODUCTS if n != self.want)}

    def oracle(self, env):
        o = "item_" + self.want.replace(" ", "_")
        x, y, _ = env.d.body(o).xpos
        goto(env, x + 0.02, y + 0.62, 0)
        pick(env, o)
        env.stow_arm()
        goto(env, 1.45, -0.35)
        goto(env, 1.45, self.tote[1] - 0.02, 90)
        env.reach(*env.robot.to_robot((*self.tote, 1.0)))
        env.reach(*env.robot.to_robot((*self.tote, 0.88)))
        env.release()
        env.finish()


BINS = {"METAL": (0.75, 0.12, 0.1), "PLASTIC": (0.9, 0.72, 0.08), "PAPER": (0.08, 0.28, 0.65)}


class RecyclingSort(Task):
    id, title, domain, robot = "office-recycling-sort", "Sort recycling into the right bins", "mobile-manipulation", TidyBot
    max_calls = 120
    start = (-0.6, 0.0, 0)
    instruction = ("Three pieces of rubbish lie on the low table to the east: a metal drinks can, a clear-blue plastic bottle "
                   "and a small cardboard box. Three open bins, labelled METAL, PLASTIC and PAPER, stand along the north "
                   "wall. Put each piece into the matching bin.")

    def build(self, rng):
        w = room("concrete", (3, 2.6), "brick")
        w.box((1.5, 0, 0.43), (0.7, 1.5, 0.04), "pine")
        for a in (1.2, 1.8):
            for c in (-0.68, 0.68):
                w.box((a, c, 0.205), (0.05, 0.05, 0.41), (0.1, 0.1, 0.1))
        ys = rng.permutation([-0.5, 0.0, 0.5])
        kinds = list(BINS)
        self.items = {k: f"trash_{k}" for k in kinds}
        for k, y in zip(kinds, ys):
            x, y = 1.35 + rng.uniform(-0.05, 0.05), y + rng.uniform(-0.08, 0.08)
            b = w.body(self.items[k], (x, y, 0.452 + 0.065), rng.uniform(0, 360), free=True)
            if k == "METAL":
                w.cyl((0, 0, -0.002), 0.033, 0.124, (0.8, 0.14, 0.12), b, mass=0.03, rough=0.25, metal=0.8)
                w.cyl((0, 0, 0.0605), 0.028, 0.004, (0.85, 0.85, 0.87), b, collide=False, mass=0, rough=0.2, metal=1)
            elif k == "PLASTIC":
                w.cyl((0, 0, -0.012), 0.033, 0.105, (0.45, 0.72, 0.88, 0.75), b, mass=0.03, rough=0.08)
                w.cyl((0, 0, 0.055), 0.015, 0.035, (0.45, 0.72, 0.88, 0.75), b, mass=0.002, rough=0.08)
                w.cyl((0, 0, 0.08), 0.017, 0.018, (0.1, 0.25, 0.7), b, mass=0.002, rough=0.4)
            else:
                w.box((0, 0, -0.014), (0.07, 0.1, 0.1), (0.66, 0.5, 0.33), parent=b, mass=0.04, rough=0.95)
                w.box((0, 0, 0.0365), (0.02, 0.1, 0.001), (0.8, 0.7, 0.5), parent=b, collide=False, mass=0)
        self.bins = {}
        for k, x in zip(rng.permutation(kinds), (-1.2, -0.3, 0.6)):
            k, y = str(k), 2.1
            self.bins[k] = (x, y)
            c = BINS[k]
            w.box((x, y, 0.02), (0.44, 0.44, 0.04), c)
            for dx, dy, sx, sy in ((0.21, 0, 0.02, 0.44), (-0.21, 0, 0.02, 0.44), (0, 0.21, 0.44, 0.02), (0, -0.21, 0.44, 0.02)):
                w.box((x + dx, y + dy, 0.28), (sx, sy, 0.52), c, rough=0.45)
            w.sign((x, y - 0.222, 0.36), 0.36, 0.14, k, -90)
            w.sign((x, 2.59, 1.1), 0.5, 0.2, k, -90)
        return w

    def goals(self, env):
        return {f"{k.lower()}_sorted": resting_in(env, self.items[k], self.bins[k], (0.2, 0.2), (0.03, 0.5)) for k in BINS}

    def oracle(self, env):
        for k in BINS:
            p = env.d.body(self.items[k]).xpos.copy()
            goto(env, 0.72, p[1], 0)
            pick(env, self.items[k])
            env.stow_arm()
            env.move(-0.4)
            bx, by = self.bins[k]
            goto(env, bx, by - 0.62, 90)
            env.reach(*env.robot.to_robot((bx, by, 0.64)))
            env.release()
            env.stow_arm()
            env.move(-0.3)
        env.finish()
