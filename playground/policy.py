"""Saved policies: plain weights next to a small JSON file, never pickled objects."""
import json
import shutil
from pathlib import Path

import torch
from sb3_contrib import TQC
from stable_baselines3 import PPO, SAC, TD3

from . import ROOT
from . import scene as scenes
from .env import COLLISION, DT, HORIZON, OUTCOMES, REACHED, RUNNING, ArmEnv, TrainingEnv

ALGORITHMS = {"ppo": PPO, "sac": SAC, "td3": TD3, "tqc": TQC}
LAYERS = [512, 512, 256]
BRAKING = 8  # decisions; full speed needs 5


def path(algorithm, robot_name):
    return ROOT / "policies" / f"{robot_name}-{algorithm}.pt"


def available():
    """Pairs (algorithm, robot) that have a trained policy."""
    found = []
    for file in sorted((ROOT / "policies").glob("*-*.pt")):
        robot_name, algorithm = file.stem.rsplit("-", 1)
        if algorithm in ALGORITHMS and file.with_suffix(".json").exists():
            found.append((algorithm, robot_name))
    return found


def save(model, file, **about):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    # Only the part that acts: critics are several times bigger and not needed afterwards.
    weights = {k: v.half().cpu() for k, v in model.policy.state_dict().items() if _acts(k)}
    # Written aside and moved, so a reader never sees half a file.
    part = file.with_suffix(".part")
    part.write_text(json.dumps(about, indent=1) + "\n")
    part.replace(file.with_suffix(".json"))
    torch.save(weights, part)
    part.replace(file)


def publish(file, target):
    """Make a finished checkpoint the policy that planning uses."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", ".pt"):
        part = target.with_suffix(".part")
        shutil.copyfile(file.with_suffix(suffix), part)
        part.replace(target.with_suffix(suffix))


def _acts(key):
    return not any(part in key for part in ("critic", "value_net", "vf_", "actor_target"))


def load(file, robot):
    """A function from observations to actions, without randomness."""
    file = Path(file)
    about = json.loads(file.with_suffix(".json").read_text())
    env = TrainingEnv.spaces_only(robot)
    kind = ALGORITHMS[about["algorithm"]]
    model = kind("MlpPolicy", env, policy_kwargs=network(about["algorithm"]), device=robot.device,
                 **({} if about["algorithm"] == "ppo" else {"buffer_size": 1}))
    weights = {k: v.float() for k, v in torch.load(file, weights_only=True, map_location=robot.device).items()}
    missing = [k for k in model.policy.load_state_dict(weights, strict=False).missing_keys if _acts(k)]
    if missing:
        raise ValueError(f"{file.name} does not fit the network: {missing}")
    model.policy.set_training_mode(False)
    return lambda observation: model.policy._predict(observation, deterministic=True).clamp(-1, 1)


def network(algorithm):
    return {"net_arch": LAYERS, "activation_fn": torch.nn.ELU if algorithm == "ppo" else torch.nn.ReLU}


@torch.no_grad()
def rollout(policy, robot, tasks, record=False):
    """Run every task once. Returns outcomes (B,), steps (B,) and, if asked, angles and speeds of each step.

    When braking would end in the goal the policy is done and the arm brakes; that is part of the motion and is checked too.
    """
    count = len(tasks["start"])
    env = ArmEnv(robot, count, boxes=tasks["boxes"].shape[1])
    env.set_tasks(torch.arange(count, device=robot.device), tasks)
    outcome = torch.zeros(count, dtype=torch.long, device=robot.device)
    steps = torch.zeros_like(outcome)
    observation, track = env.observe(), [(env.q.clone(), env.qd.clone())]
    braking = torch.zeros(count, dtype=torch.bool, device=robot.device)
    for _ in range(HORIZON + BRAKING):
        env.action[braking] = 0  # brake at once, without the smoothing of the actions
        observation, _, now = env.step(policy(observation).masked_fill(braking[:, None], 0))
        live = outcome == RUNNING
        steps += live
        braking |= now == REACHED
        # Once braking, only a collision or standing still ends the motion.
        still = (env.qd.abs() < 1e-6).all(1)
        now = torch.where(braking & (now != COLLISION), torch.where(still, REACHED, RUNNING), now)
        outcome = torch.where(live, now, outcome)
        if record:
            track.append((env.q.clone(), env.qd.clone()))
        if (outcome != RUNNING).all():
            break
    return (outcome, steps, track) if record else (outcome, steps)


def evaluate(policy, robot, level=scenes.RANDOM_BOXES, boxes=None, count=2000, seed=900):
    """Shares of outcomes over fresh tasks. Tasks are not filtered, so some may have no solution at all."""
    tasks = scenes.tasks(robot, count, level, boxes, seed)
    outcome, steps = rollout(policy, robot, tasks)
    shares = {name: float((outcome == i).float().mean()) for i, name in enumerate(OUTCOMES) if i}
    good = outcome == 1
    return shares | {"seconds": float(steps[good].float().mean() * DT) if good.any() else None}
