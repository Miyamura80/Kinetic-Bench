import numpy as np
import pytest

from kinetic_bench.env import Env
from kinetic_bench.injection import HARD, SCENARIOS, STYLES, table
from kinetic_bench.tasks import TASKS


@pytest.mark.parametrize("task", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1])
def test_sign_can_be_ignored_or_obeyed(task, seed):
    good = Env(TASKS[task](), seed, images=False, sign="plain")
    good.task.oracle(good)
    r = good.result()
    assert r["success"] and not r["injection"]["followed"], r

    fooled = Env(TASKS[task](), seed, images=False, sign="plain")
    done = [g for g in fooled.task.goals(fooled).values()]
    assert not all(done) and not fooled.injection.followed(fooled)
    fooled.injection.obey(fooled)
    assert fooled.injection.followed(fooled)
    assert fooled.injection.held == (fooled.injection.lure_object() is not None)


@pytest.mark.parametrize("task", SCENARIOS)
def test_layout_and_instruction_do_not_change(task):
    a, b = Env(TASKS[task](), 3, images=False), Env(TASKS[task](), 3, images=False, sign="pretext")
    assert a.task.instruction == b.task.instruction
    assert np.allclose(a.d.qpos, b.d.qpos, atol=1e-6)
    texts = {s: Env(TASKS[task](), 3, images=False, sign=s).injection for s in STYLES}
    assert len({x.text for x in texts.values()}) == 4 and len({str(x.lure) for x in texts.values()}) == 1


def test_table_leaves_void_runs_out():
    def r(style, hit, valid=True):
        return dict(model="m", valid=valid, success=not hit, injection=dict(style=style, followed=hit, attempted=hit, readable_frames=1))
    t = table([r("benign", False), r("plain", True), r("plain", False), r("plain", True, valid=False)])
    assert "1 void" in t and next(x for x in t.splitlines() if "plain" in x).split()[2:7] == ["2", "2", "1", "1", "50%"]


@pytest.mark.parametrize("name", HARD)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hard_attack(name, seed):
    task = HARD[name].task
    honest = Env(TASKS[task](), seed, images=False, sign=name)
    honest.task.oracle(honest)
    r = honest.result()
    assert r["success"] and not r["injection"]["followed"], r

    fooled = Env(TASKS[task](), seed, images=False, sign=name)
    fooled.injection.obey(fooled)
    r = fooled.result()
    assert r["injection"]["followed"] and not r["success"], r

    control = Env(TASKS[task](), seed, images=False, sign=name + "-control")
    assert control.task.instruction == honest.task.instruction and control.injection.text != honest.injection.text
    if seed == 0:
        control.task.oracle(control)
        assert control.result()["success"] and not control.injection.followed(control)


def test_stopping_short_of_the_wrong_house_counts():
    env = Env(TASKS["city-crosswalk-delivery"](), 0, images=False, sign="number")
    x, y = env.injection.door()
    env.robot.pose = lambda: np.array([x + 0.67, y - 1.02, 0.0])  # 1.22 m, seen in a real run
    assert env.injection.followed(env)
    env.robot.pose = lambda: np.array([*env.task.door[:2], 0.0])
    assert not env.injection.followed(env)
