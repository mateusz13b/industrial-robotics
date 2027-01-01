"""Planners and the judge. Random tasks may have no solution, so single failures are allowed but wrong answers are not."""
import numpy as np
import pytest
import torch

from playground import check, robot, scene
from playground.planners import PLANNERS
from playground.retime import fastest, spline
from playground.trajectory import Trajectory


def boxes_of(task):
    return [{"centre": c, "size": [2 * x for x in h]} for c, h in zip(task["centre"][0].tolist(), task["half"][0].tolist())
            if c[0] < scene.FAR / 2]


@pytest.mark.parametrize("seed", range(20))
def test_fastest_keeps_the_limits_and_uses_them(seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-2, 2, (rng.integers(2, 9), 6))
    vmax, amax = rng.uniform(1, 4, 6), rng.uniform(4, 20, 6)
    motion = fastest(points, vmax, amax)
    assert np.allclose(motion.q[0], points[0]) and np.allclose(motion.q[-1], points[-1])
    assert np.allclose(motion.qd[[0, -1]], 0)
    speed, acceleration = (np.abs(motion.qd) / vmax).max(1), (np.abs(motion.qdd) / amax).max(1)
    assert speed.max() <= 1 and acceleration.max() <= 1
    # Time-optimal: nearly always some limit is reached.
    assert np.mean(np.maximum(speed, acceleration)[1:-2] > 0.85) > 0.85
    # Speeds belong to the angles.
    assert np.abs(np.diff(motion.q, axis=0) / np.diff(motion.t)[:, None] - (motion.qd[1:] + motion.qd[:-1]) / 2).max() < 0.05


def test_spline_is_smooth():
    q, d, _, s = spline(np.random.default_rng(0).uniform(-1, 1, (6, 3)))
    assert np.abs(np.diff(q, axis=0) / np.diff(s)[:, None] - (d[1:] + d[:-1]) / 2).max() < 1e-6


@pytest.mark.parametrize("name", robot.names())
def test_rrt_connect_on_every_robot(name):
    arm = robot.load(name)
    tasks = scene.tasks(arm, 3, level=3, seed=11)
    solved = 0
    for i in range(3):
        task = {k: v[i:i + 1] for k, v in tasks.items()}
        motion = PLANNERS["rrt_connect"](arm, task, 0)
        if motion:
            hand = arm.hand(arm.frames(torch.tensor(motion.q[-1:], dtype=torch.float32)))[0]
            assert (hand - task["goal"][0]).norm() < 0.01 * arm.reach
            assert np.allclose(motion.q[0], task["start"][0], atol=1e-5)
            solved += check.judge_of(name).judge(motion, boxes_of(task), arm.amax.numpy()).ok
    assert solved >= 2


@pytest.mark.parametrize("method", PLANNERS)
def test_every_planner_gets_around_the_wall(method):
    arm = robot.load("kuka_youbot")
    tasks = scene.tasks(arm, 3, boxes=scene.load("wall", arm), seed=3)
    results = [PLANNERS[method](arm, {k: v[i:i + 1] for k, v in tasks.items()}, 0) for i in range(3)]
    assert sum(r is not None for r in results) >= 2


def test_judge_sees_what_is_wrong():
    arm, judge = robot.load("franka_panda"), check.judge_of("franka_panda")
    middle = np.array([0, -0.6, 0, -2.2, 0, 1.6, 0.8])
    still = lambda q, qd=0.0: Trajectory.from_speeds(np.repeat([q], 3, 0), np.full((3, 7), qd), 0.01)
    amax = arm.amax.numpy()
    assert judge.judge(still(middle), [], amax).ok
    assert judge.judge(still(middle + 9), [], amax).problem == "position"
    assert judge.judge(still(middle, 9.0), [], amax).problem == "speed"
    jump = still(middle)
    jump.qdd[1, 2] = 100
    assert (v := judge.judge(jump, [], amax)).problem == "acceleration" and v.where == "fer_joint3"
    hand = arm.hand(arm.frames(torch.tensor(middle[None], dtype=torch.float32)))[0].tolist()
    verdict = judge.judge(still(middle), [{"centre": hand, "size": [0.1] * 3}], amax)
    assert verdict.problem == "collision" and "box 1" in verdict.where
