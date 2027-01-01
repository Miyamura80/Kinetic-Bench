from __future__ import annotations

import numpy as np

from ..robots import Robot


class Task:
    """Subclass, fill in the class fields and implement build / goals / oracle."""

    id: str
    title: str
    domain: str
    robot: type[Robot]
    max_calls = 60
    start = (0.0, 0.0, 0.0)  # x, y, heading in degrees
    instruction: str

    def build(self, rng: np.random.Generator):
        """Create and return the World. Everything that varies must come from rng."""
        raise NotImplementedError

    def tick(self, env):
        """Runs every physics step: animate actors, check rules."""

    def on_photo(self, env):
        pass

    def goals(self, env) -> dict[str, float]:
        """Named sub-goals in [0, 1]; success needs all of them at 1."""
        raise NotImplementedError

    def oracle(self, env):
        """Solve the task with privileged state, using only agent tools."""
        raise NotImplementedError


def goto(env, x, y, heading=None):
    """Oracle helper: face the goal, walk there in bounded legs, then face `heading`."""
    for _ in range(20):
        p = env.robot.pose()
        d = np.array([x, y]) - p[:2]
        dist = np.hypot(*d)
        if dist < 0.04 or env.over:
            break
        turn = np.degrees((np.arctan2(d[1], d[0]) - p[2] + np.pi) % (2 * np.pi) - np.pi)
        env.move(min(dist, 5.0), 0, turn)
    if heading is not None:
        p = env.robot.pose()
        env.move(0, 0, (heading - np.degrees(p[2]) + 180) % 360 - 180)


def fly_to(env, x, y, z, heading):
    for _ in range(20):
        p, alt = env.robot.pose(), env.d.xpos[env.robot.root_id][2]
        turn = (heading - np.degrees(p[2]) + 180) % 360 - 180
        a = np.radians(heading)
        d = np.array([x, y]) - p[:2]
        f, l, u = d @ [np.cos(a), np.sin(a)], d @ [-np.sin(a), np.cos(a)], z - alt
        if max(abs(f), abs(l), abs(u)) < 0.12 and abs(turn) < 3:
            return
        env.fly(np.clip(f, -10, 10), np.clip(l, -10, 10), np.clip(u, -10, 10), turn)


def pick(env, obj):
    env.reach(*env.robot.to_robot(env.d.body(obj).xpos))
    return env.grasp()[0]


def place(env, point):
    env.reach(*env.robot.to_robot(point))
    return env.release()[0]


def resting_in(env, obj, center, half, z=None):
    """Object let go of and at rest inside a box region."""
    p = env.d.body(obj).xpos
    inside = abs(p[0] - center[0]) <= half[0] and abs(p[1] - center[1]) <= half[1]
    level = z is None or z[0] <= p[2] <= z[1]
    v = env.d.cvel[env.m.body(obj).id][3:]
    return bool(inside and level and env.robot.held != obj and not env.touching(obj) and np.linalg.norm(v) < 0.1)
