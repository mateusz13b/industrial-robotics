"""Train one policy. The same settings for every robot; only the algorithm has its own.

    python -m playground.train --robot kuka_youbot --algorithm ppo --minutes 10
"""
import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback

from . import policy as policies
from . import robot as robots
from . import scene as scenes
from .env import TrainingEnv

# Many arms in parallel, so few steps of each: off-policy methods get several updates per round.
SETTINGS = {
    "ppo": {"arms": 4096, "n_steps": 32, "batch_size": 16384, "n_epochs": 5, "learning_rate": 5e-4,
            "gamma": 0.99, "gae_lambda": 0.95, "ent_coef": 0.0, "target_kl": 0.02, "max_grad_norm": 1.0},
    "sac": {"arms": 1024, "buffer_size": 1_000_000, "batch_size": 4096, "learning_rate": 5e-4, "gamma": 0.99,
            "train_freq": 1, "gradient_steps": 4, "learning_starts": 20_000, "ent_coef": "auto_0.1"},
    "td3": {"arms": 1024, "buffer_size": 1_000_000, "batch_size": 4096, "learning_rate": 5e-4, "gamma": 0.99,
            "train_freq": 1, "gradient_steps": 4, "learning_starts": 20_000},
    "tqc": {"arms": 1024, "buffer_size": 1_000_000, "batch_size": 4096, "learning_rate": 5e-4, "gamma": 0.99,
            "train_freq": 1, "gradient_steps": 4, "learning_starts": 20_000, "ent_coef": "auto_0.1"},
}


class Progress(BaseCallback):
    """Reports outcomes, saves checkpoints and stops in time."""

    def __init__(self, seconds, report, checkpoint=None, every=5.0, should_stop=lambda: False):
        super().__init__()
        self.seconds, self.report, self.checkpoint = seconds, report, checkpoint
        self.every, self.should_stop = every, should_stop

    def _on_training_start(self):
        self.begin = self.last = time.time()
        self.rate = self.model.learning_rate

    def _on_rollout_start(self):
        # Large steps first, small ones at the end.
        left = 1 - min((time.time() - self.begin) / self.seconds, 1)
        rate = self.rate * (0.1 + 0.9 * left)
        self.model.lr_schedule = lambda _: rate

    def _on_step(self):
        now = time.time()
        if now - self.last >= self.every and (summary := self.training_env.summary()):
            self.last = now
            self.report({"seconds": now - self.begin, "steps": self.num_timesteps, **summary})
            if self.checkpoint:
                self.checkpoint(self.model)
            if self.should_stop():
                return False
        return now - self.begin < self.seconds


def train(robot_name, algorithm, minutes, report, scene=None, seed=0, device="cuda", file=None,
          arms=None, should_stop=lambda: False):
    """Train and save a policy. scene=None means random scenes."""
    torch.manual_seed(seed)
    robot = robots.load(robot_name, device)
    settings = dict(SETTINGS[algorithm])
    count = arms or (settings["arms"] if str(device).startswith("cuda") else 256)  # a processor cannot move thousands
    del settings["arms"]
    if "batch_size" in settings:
        settings["batch_size"] = min(settings["batch_size"], count * settings.get("n_steps", 32))
    boxes = scenes.load(scene, robot) if scene else None
    env = TrainingEnv(robot, count, boxes=boxes, seed=seed + 1, compiled=str(device).startswith("cuda"))
    network = policies.network(algorithm) | ({"log_std_init": -0.5} if algorithm == "ppo" else {})
    model = policies.ALGORITHMS[algorithm]("MlpPolicy", env, policy_kwargs=network, device=device, seed=seed, **settings)
    file = file or policies.path(algorithm, robot_name)
    about = {"algorithm": algorithm, "robot": robot_name, "scene": scene or "random", "seed": seed, "minutes": minutes}
    checkpoint = lambda m: policies.save(m, file, **about, steps=m.num_timesteps, level=env.level)
    model.learn(10 ** 12, callback=Progress(minutes * 60, report, checkpoint, should_stop=should_stop))
    checkpoint(model)
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True, choices=robots.names())
    parser.add_argument("--algorithm", default="ppo", choices=SETTINGS)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--scene", choices=scenes.names(), help="default: random scenes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--file", type=Path, help="where checkpoints go; default: the policies folder")
    parser.add_argument("--no-evaluation", action="store_true")
    args = parser.parse_args()
    show = lambda row: print(json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
    file = train(args.robot, args.algorithm, args.minutes, show, args.scene, args.seed, args.device, args.file)
    if args.no_evaluation:
        return
    robot = robots.load(args.robot, args.device)
    policy = policies.load(file, robot)
    for name, boxes in [("random", None), *((s, scenes.load(s, robot)) for s in scenes.names())]:
        print(name, json.dumps({k: v and round(v, 3) for k, v in policies.evaluate(policy, robot, boxes=boxes).items()}), flush=True)


if __name__ == "__main__":
    main()
