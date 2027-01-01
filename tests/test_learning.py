"""Every algorithm trains for a moment, saves itself and acts the same after loading."""
import pytest
import torch

from playground import policy, robot, scene, train

NAME = robot.names()[0]


@pytest.mark.parametrize("algorithm", policy.ALGORITHMS)
def test_train_save_load(algorithm, tmp_path):
    rows = []
    file = train.train(NAME, algorithm, 0.02, rows.append, device="cpu", arms=16, file=tmp_path / "p.pt")
    arm = robot.load(NAME)
    act = policy.load(file, arm)
    tasks = scene.tasks(arm, 8, level=2)
    outcome, steps, track = policy.rollout(act, arm, tasks, record=True)
    assert (outcome > 0).all() and steps.max() == len(track) - 1
    assert torch.equal(policy.rollout(policy.load(file, arm), arm, tasks)[0], outcome)
