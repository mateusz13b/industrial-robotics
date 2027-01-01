"""The learning environment: one for all robots, scenes and algorithms. Thousands of arms step together."""
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from . import scene as scenes

DT = 0.05          # s, one decision
CHECKS = 3         # collision checks inside one decision
HORIZON = 160      # decisions, 8 s
TOLERANCE = 0.02   # of the reach: how near the goal the hand has to stop
JERK = 0.03        # price of changing the acceleration
FOLLOW = 0.5       # share of a new action that counts at once; the rest stays with the last one, against shaking
CRASH = 5.0        # price of a collision; arriving pays 10
RUNNING, REACHED, COLLISION, TIMEOUT = range(4)
TERMS = ["progress", "last_steps", "reached", "collision", "time", "too_close", "jerk"]
OUTCOMES = ["running", "reached", "collision", "timeout"]


class ArmEnv:
    """Batched kinematic arm. The action is the wanted speed of every joint as a share of its limit.

    Limits of position, speed and acceleration hold by construction, whatever the action is.
    """

    def __init__(self, robot, count, compiled=False):
        self.robot, self.count, self.device = robot, count, robot.device
        links = robot.sphere_link.unique()[1:]  # without the base
        # Spheres of every link, as one table; short rows repeat their last sphere.
        rows = [(robot.sphere_link == link).nonzero()[:, 0] for link in links]
        longest = max(map(len, rows))
        self.members = torch.stack([torch.cat([m, m[-1:].expand(longest - len(m))]) for m in rows])
        # Compiling takes half a minute and makes long trainings several times faster.
        self.advance = torch.compile(self._advance, dynamic=False) if compiled else self._advance
        self.obs_size = 7 * robot.n + 9 + 4 * len(links) + 1
        z = lambda *s: torch.zeros(count, *s, device=self.device)
        self.q, self.qd, self.push, self.action = (z(robot.n) for _ in range(4))
        self.goal, self.centre, self.half = z(3), z(scenes.MAX_BOXES, 3), z(scenes.MAX_BOXES, 3)
        self.steps, self.distance = z().long(), z()

    def set_tasks(self, which, tasks):
        self.q[which], self.goal[which] = tasks["start"], tasks["goal"]
        self.centre[which], self.half[which] = tasks["centre"], tasks["half"]
        self.qd[which] = self.push[which] = self.action[which] = 0
        self.steps[which] = 0
        frames = self.robot.frames(self.q[which])
        self.distance[which] = (self.robot.hand(frames) - self.goal[which]).norm(dim=-1)

    def next_speed(self, q, v, action):
        """Joint speed after one decision: the wanted one, as far as the limits allow."""
        r, step = self.robot, self.robot.amax * DT
        want = action.clamp(-1, 1) * r.vmax
        # Fastest speed from which the joint can still stop before the end of its range.
        brake = lambda gap, v: -step / 2 + (step ** 2 / 4 + 2 * r.amax * gap - step * v).clamp(min=0).sqrt()
        want = torch.minimum(want, brake(r.upper - q, v))
        want = torch.maximum(want, -brake(q - r.lower, -v))
        return torch.maximum(torch.minimum(want, v + step), v - step)

    def brake_pose(self, q, v):
        """Where the arm stops when every joint brakes as hard as it may, in whole decisions."""
        step = self.robot.amax * DT
        speed = v.abs()
        k = (speed / step).floor()
        return q + v.sign() * DT * (k * speed - step * k * k / 2 + (speed - k * step) / 2)

    def observe(self, which=slice(None)):
        q = self.q[which]
        frames = self.robot.frames(q)
        centres = self.robot.spheres(frames)
        return self._features(q, self.qd[which], self.push[which], self.action[which], frames, centres, self.robot.self_gap(centres),
                              self.goal[which], self.centre[which], self.half[which])

    def _features(self, q, qd, push, action, frames, centres, self_gap, goal, box_centre, box_half):
        r = self.robot
        hand = r.hand(frames)
        gap, direction = scenes.obstacle_gap(r, centres, box_centre, box_half)
        # The nearest sphere of every link: how far its obstacle is and in which direction.
        by_link = gap[:, self.members]
        near, which = by_link.min(-1)
        sphere = self.members.expand(len(q), -1, -1).gather(2, which[..., None])
        toward = direction.gather(1, sphere.expand(-1, -1, 3))
        near = torch.cat([(near / r.reach / 0.3).clamp(-1, 1)[..., None], toward], -1).flatten(1)
        to_goal = (goal - hand) / r.reach
        length = to_goal.norm(dim=-1, keepdim=True)
        return torch.cat([
            2 * (q - r.lower) / (r.upper - r.lower) - 1, q.sin(), q.cos(),
            qd / r.vmax, push / r.amax, action, (r.amax * DT / r.vmax).expand(len(q), -1),
            to_goal, to_goal / length.clamp(min=0.05), (hand - r.shoulder) / r.reach,
            (self_gap[:, None] / r.reach / 0.3).clamp(-1, 1), near], 1)

    def _advance(self, q, qd, push, action_before, action, distance, steps, goal, box_centre, box_half):
        """One decision as a pure function of tensors, so that it can be compiled. push: the last acceleration."""
        r, count = self.robot, len(q)
        action = action.clamp(-1, 1) * FOLLOW + action_before * (1 - FOLLOW)
        v = self.next_speed(q, qd, action)
        a = (v - qd) / DT
        t = torch.arange(1, CHECKS + 1, device=q.device)[:, None, None] * DT / CHECKS
        frames = r.frames((q + qd * t + a * t * t / 2).reshape(-1, r.n))
        centres = r.spheres(frames)
        gap = scenes.gap_only(r, centres, box_centre.repeat(CHECKS, 1, 1), box_half.repeat(CHECKS, 1, 1))
        gap = gap.amin(1).view(CHECKS, count).amin(0)
        q = q + (qd + v) / 2 * DT
        frames, centres = frames[-count:], centres[-count:]
        # The arm moves slowly against itself, so one check at the end of the decision is enough.
        self_gap = r.self_gap(centres)
        gap = torch.minimum(gap, self_gap)

        before, distance = distance, (r.hand(frames) - goal).norm(dim=-1)
        hit = gap < 0
        stop = r.hand(r.frames(self.brake_pose(q, v)))
        reached = ((stop - goal).norm(dim=-1) < TOLERANCE * r.reach) & ~hit
        late = (steps + 1 >= HORIZON) & ~hit & ~reached
        outcome = hit * COLLISION + reached * REACHED + late * TIMEOUT

        near = lambda d: torch.exp(-d / (0.05 * r.reach))
        terms = torch.stack([
            10 * (before - distance) / r.reach,
            # Paid for coming closer, not for being close: hovering next to the goal must earn nothing.
            3 * (near(distance) - near(before)),
            10. * reached,
            -CRASH * hit,
            torch.full_like(distance, -0.02),
            -0.05 * (1 - gap / (0.02 * r.reach)).clamp(0, 1),
            # Jerk: an arm that shakes is no use on a real robot.
            -JERK * ((a - push) / r.amax).square().mean(1),
        ])
        features = self._features(q, v, a, action, frames, centres, self_gap, goal, box_centre, box_half)
        return q, v, a, action, distance, outcome, terms, features

    def step(self, action):
        self.q, self.qd, self.push, self.action, self.distance, outcome, terms, features = (x.clone() for x in self.advance(
            self.q, self.qd, self.push, self.action, action, self.distance, self.steps, self.goal, self.centre, self.half))
        self.steps = self.steps + 1
        self.terms = dict(zip(TERMS, terms))
        return features, terms.sum(0), outcome


class TrainingEnv(VecEnv):
    """ArmEnv for Stable-Baselines3, with tasks that get harder as the policy gets better."""

    def __init__(self, robot, count, max_level=scenes.MAX_BOXES, boxes=None, seed=0, compiled=False):
        self.arm, self.boxes, self.seed_ = ArmEnv(robot, count, compiled), boxes, seed
        self.pool_size = 5 * count
        self.max_level = 0 if boxes is not None else max_level
        self.level, self.pools, self.recent = 0, {}, []
        box = lambda n, b: spaces.Box(-b, b, (n,), np.float32)
        super().__init__(count, box(self.arm.obs_size, np.inf), box(robot.n, 1.0))

    @classmethod
    def spaces_only(cls, robot):
        """The smallest environment: loading a policy needs only the sizes."""
        return cls(robot, 1)

    def _pool(self, level):
        if level not in self.pools:
            self.pools[level] = scenes.tasks(self.arm.robot, self.pool_size, level, self.boxes, self.seed_ * 1000 + level)
        return self.pools[level]

    def _restart(self, which):
        # Half of the arms train on the current level, the rest on all levels below it.
        old = torch.rand(len(which), device=self.arm.device) < 0.5
        levels = torch.where(old, (torch.rand(len(which), device=self.arm.device) * (self.level + 1)).long(), self.level)
        for level in levels.unique().tolist():
            part, pool = which[levels == level], self._pool(level)
            pick = torch.randint(self.pool_size, (len(part),), device=self.arm.device)
            self.arm.set_tasks(part, {k: v[pick] for k, v in pool.items()})

    def reset(self):
        self._restart(torch.arange(self.num_envs, device=self.arm.device))
        self.returns = torch.zeros(self.num_envs, device=self.arm.device)
        return self.arm.observe().cpu().numpy()

    def step_async(self, actions):
        self.actions = torch.as_tensor(actions, device=self.arm.device)

    def step_wait(self):
        obs, reward, outcome = self.arm.step(self.actions)
        self.returns += reward
        infos = [{} for _ in range(self.num_envs)]
        done = (outcome != RUNNING).nonzero()[:, 0]
        if len(done):
            last, results = obs[done].cpu().numpy(), outcome[done].tolist()
            self.recent += list(zip(results, self.returns[done].tolist()))
            for i, index in enumerate(done.tolist()):
                infos[index] = {"terminal_observation": last[i], "TimeLimit.truncated": results[i] == TIMEOUT}
            self.returns[done] = 0
            self._restart(done)
            obs[done] = self.arm.observe(done)
        return obs.cpu().numpy(), reward.cpu().numpy(), (outcome != RUNNING).cpu().numpy(), infos

    def summary(self):
        """Shares of outcomes since the last call; raises the level when the arm does well."""
        if len(self.recent) < 500:
            return None
        outcome, returns = np.array(self.recent).T
        self.recent = []
        out = {name: float((outcome == i).mean()) for i, name in enumerate(OUTCOMES) if i}
        out |= {"return": float(returns.mean()), "level": self.level}
        if out["reached"] > 0.7 and self.level < self.max_level:
            self.level += 1
        return out

    def close(self): pass
    def get_attr(self, name, indices=None): return [getattr(self, name, None)] * self.num_envs
    def set_attr(self, name, value, indices=None): setattr(self, name, value)
    def env_method(self, name, *args, indices=None, **kwargs): raise NotImplementedError
    def env_is_wrapped(self, wrapper, indices=None): return [False] * self.num_envs
