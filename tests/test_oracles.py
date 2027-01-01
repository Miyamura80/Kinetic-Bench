"""Every task must be solvable through the agent tools, on several seeds."""

import os

import pytest

from kinetic_bench.env import Env
from kinetic_bench.tasks import TASKS

SEEDS = range(int(os.environ.get("KINETIC_TEST_SEEDS", "2")))
assert SEEDS, "KINETIC_TEST_SEEDS must be at least 1"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("task_id", TASKS)
def test_oracle_solves(task_id, seed):
    env = Env(TASKS[task_id](), seed, images=False)
    env.task.oracle(env)
    r = env.result()
    assert r["success"], r
    assert r["score"] == 1.0, r


@pytest.mark.parametrize("task_id", TASKS)
def test_doing_nothing_fails(task_id):
    env = Env(TASKS[task_id](), 0, images=False)
    env.finish("")
    r = env.result()
    assert not r["success"] and r["score"] == 0.0, r
