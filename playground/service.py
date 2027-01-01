"""Everything an interface can ask for. The web API, the command line and a later ROS 2 bridge call the same functions."""
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import yaml

from . import ROOT, metrics, objects
from . import policy as policies
from . import robot as robots
from . import scene as scenes
from .check import judge_of
from .env import DT, OUTCOMES
from .errors import Invalid, NotFound
from .planners import PLANNERS
from .trajectory import Trajectory

RANDOM_SCENE = "random"


@dataclass
class Plan:
    outcome: str                    # reached, collision, timeout or no_path
    planning_seconds: float
    trajectory: Trajectory | None
    hand_path: list | None          # (T, 3) metres
    goal_error: float | None        # metres, at the end
    verdict: str | None             # of the judge: ok, or what is wrong
    boxes: list                     # the scene as it was
    metrics: dict | None


class Playground:
    def __init__(self, device="cpu", find_scene=lambda name: None):
        """find_scene: placed objects of a scene that an interface keeps itself, or None."""
        self.device, self.find_scene = device, find_scene
        self._lock = threading.Lock()  # one computation at a time: they share the GPU and the cached robots

    # What there is

    def robots(self):
        about = yaml.safe_load((ROOT / "robots" / "robots.yaml").read_text(encoding="utf-8"))["robots"]
        return [{"name": n, "model": about.get(n, {}).get("model", n), "note": about.get(n, {}).get("note")}
                for n in robots.names()]

    def scenes(self):
        return [*scenes.names(), RANDOM_SCENE]

    def methods(self, robot_name):
        """Planners work with every robot; a learned policy only with the robot it was trained on."""
        self._check_robot(robot_name)
        trained = [a for a, r in policies.available() if r == robot_name]
        return [{"name": n, "kind": "planner"} for n in PLANNERS] + [{"name": n, "kind": "policy"} for n in trained]

    def describe(self, robot_name):
        arm = self.robot(robot_name)
        return {"name": robot_name, "joints": arm.joints, "reach": arm.reach,
                **{k: getattr(arm, a).tolist() for k, a in
                   (("lower", "lower"), ("upper", "upper"), ("max_speed", "vmax"), ("max_acceleration", "amax"))},
                "spheres": {"link": arm.sphere_link.tolist(), "centre": arm.sphere_local.tolist(),
                            "radius": arm.sphere_radius.tolist()}}

    def robot(self, name):
        self._check_robot(name)
        with self._lock:
            return robots.load(name, self.device)

    @staticmethod
    def _check_robot(name):
        if name not in robots.names():  # also keeps paths out of names
            raise NotFound(f"no robot '{name}'")

    def check(self, robot_name, scene):
        """Raises NotFound unless a training can use both. Own scenes of users are not for training."""
        self._check_robot(robot_name)
        if scene not in self.scenes():
            raise NotFound(f"no scene '{scene}'")

    def _boxes(self, arm, scene, seed):
        if scene == RANDOM_SCENE:
            generator = torch.Generator(arm.device).manual_seed(seed)
            return scenes.random_boxes(arm, 1, scenes.RANDOM_BOXES, generator)[0]
        if scene in scenes.names():
            return scenes.load(scene, arm)
        items = self.find_scene(scene)
        if items is None:
            raise NotFound(f"no scene '{scene}'")
        return scenes.from_boxes(objects.place(items), arm)

    def boxes(self, robot_name, scene, scene_seed=0):
        """Boxes of a scene in metres, for drawing."""
        return scenes.to_boxes(self._boxes(self.robot(robot_name), scene, scene_seed))

    def random_task(self, robot, scene, scene_seed=0, seed=0):
        """A start pose and a goal point that some free pose reaches."""
        arm = self.robot(robot)
        with self._lock:
            try:
                task = scenes.tasks(arm, 1, boxes=self._boxes(arm, scene, scene_seed), seed=seed)
            except ValueError as error:
                raise Invalid(str(error)) from error
        return {"start": task["start"][0].tolist(), "goal": task["goal"][0].tolist()}

    # Planning

    def plan(self, robot, scene, method, start, goal, scene_seed=0, seed=0, checkpoint=None):
        """checkpoint: a policy file to use instead of the published one, to watch a training."""
        arm = self.robot(robot)
        if checkpoint is None and method not in [m["name"] for m in self.methods(robot)]:
            raise NotFound(f"no method '{method}' for robot '{robot}'")
        if len(start) != arm.n:
            raise Invalid(f"start needs {arm.n} joint angles, got {len(start)}")
        with self._lock:
            task = self._task(arm, scene, scene_seed, start, goal)
            planner = PLANNERS.get(method) if checkpoint is None else None
            act = None if planner else self._load_policy(arm, checkpoint or policies.path(method, robot))
            begin = time.perf_counter()
            if planner:
                trajectory = planner(arm, task, seed)
                outcome = "reached" if trajectory else "no_path"
            else:
                trajectory, outcome = self._follow_policy(arm, act, task)
            seconds = time.perf_counter() - begin
            if trajectory is None:
                return Plan(outcome, seconds, None, None, None, None, scenes.to_boxes(task["boxes"][0]), None)
            hand = arm.hand(arm.frames(torch.tensor(trajectory.q, dtype=torch.float32, device=arm.device))).cpu().numpy()
            measured = metrics.measure(arm, trajectory, task["boxes"][0])
            # The judge keeps one simulation per robot, so it needs the lock too.
            boxes = scenes.to_boxes(task["boxes"][0])
            verdict = judge_of(robot).judge(trajectory, boxes, arm.amax.cpu().numpy())
        error = float(np.linalg.norm(hand[-1] - np.asarray(goal)))
        text = "ok" if verdict.ok else f"{verdict.problem}: {verdict.where} at {verdict.time:.2f} s"
        return Plan(outcome, seconds, trajectory, np.round(hand, 5).tolist(), error, text, boxes, measured)

    def _task(self, arm, scene, scene_seed, start, goal):
        if np.linalg.norm(goal) > 10 * arm.reach:
            raise Invalid(f"the goal is far outside the reach of {arm.reach:.2f} m")
        task = {"boxes": self._boxes(arm, scene, scene_seed)[None],
                "start": torch.tensor([start], dtype=torch.float32, device=arm.device),
                "goal": torch.tensor([goal], dtype=torch.float32, device=arm.device)}
        if ((task["start"] < arm.lower - 1e-4) | (task["start"] > arm.upper + 1e-4)).any():
            raise Invalid("start pose is outside the joint limits")
        if scenes.clearance(arm, task["start"], task["boxes"])[0] < 0:
            raise Invalid("start pose is in collision")
        return task

    @staticmethod
    def _load_policy(arm, file):
        try:
            return _policy(file, file.stat().st_mtime_ns, arm)
        except Exception as error:  # a damaged file can raise anything while it is read
            raise Invalid(f"the saved policy cannot be used, train it again: {error}") from error

    @staticmethod
    def _follow_policy(arm, act, task):
        outcome, steps, track = policies.rollout(act, arm, task, record=True)
        q, qd = (torch.cat(x).cpu().numpy() for x in zip(*track[:int(steps[0]) + 1]))
        return Trajectory.from_speeds(q, qd, DT), OUTCOMES[int(outcome[0])]


@lru_cache(maxsize=16)
def _policy(file, changed, arm):
    """changed is part of the key, so a policy trained again is read again."""
    return policies.load(file, arm)
