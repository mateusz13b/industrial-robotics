"""Planners that bend a first guess until it is free and smooth: CHOMP, STOMP and TrajOpt.

All start from the same guesses, straight lines to several goal poses and bent ones, and work on all of them at once.
"""
import time

import torch

from ..scene import gap_only
from .problem import Problem

POINTS = 30  # poses of a path between start and goal


class Bundle:
    """Several paths of one problem (S, POINTS, n) with fixed ends, and their costs."""

    def __init__(self, robot, task, seed, count=16):
        self.p = Problem(robot, task, seed)
        goals = self.p.goals(count)
        self.ok = len(goals) > 0
        if not self.ok:
            return
        device, n = robot.device, robot.n
        self.goal = goals[torch.arange(count, device=device) % len(goals)]
        self.start = self.p.start.expand(count, -1)
        share = torch.linspace(0, 1, POINTS + 2, device=device)[1:-1, None]
        x = self.start[:, None] + share * (self.goal - self.start)[:, None]
        # Every second guess bends through a random pose, to get around obstacles on different sides.
        bend = self.p.sample(count)[:, None] - (self.start + self.goal)[:, None] / 2
        bend[::2] = 0
        self.x = self.clamp(x + 0.5 * torch.sin(torch.pi * share) * bend)
        # Second differences: x' A x is the squared acceleration of a path.
        D = torch.zeros(POINTS + 2, POINTS + 2, device=device)
        i = torch.arange(POINTS + 2, device=device)
        D[i, i] = -2
        D[i[1:], i[1:] - 1] = D[i[:-1], i[:-1] + 1] = 1
        D[0, 1] = D[-1, -2] = 2  # at rest at both ends
        inner = D[:, 1:-1]
        self.A = inner.T @ inner
        self.Ainv = torch.linalg.inv(self.A)
        self.n = n

    def clamp(self, x):
        return torch.minimum(torch.maximum(x, self.p.robot.lower), self.p.robot.upper)

    def whole(self, x):
        return torch.cat([self.start[:, None], x, self.goal[:, None]], 1)

    def collision(self, x, room=3.0):
        """Cost of being closer to anything than room times the margin, at all poses and between them (S, POINTS * 2 + 2)."""
        r, p = self.p.robot, self.p
        q = self.whole(x)
        q = torch.cat([q, (q[:, 1:] + q[:, :-1]) / 2], 1)
        centres = r.spheres(r.frames(q.reshape(-1, r.n)))
        safe = room * 0.008 * r.reach
        outside = (safe - gap_only(r, centres, p.centre, p.half)).clamp(min=0)
        inside = (safe - r.self_gap(centres)).clamp(min=0)
        return ((outside.sum(1) + inside) / r.reach).view(q.shape[:2])

    def finished(self, x):
        """The best path that is already free, as a motion."""
        q = self.whole(x)
        a, b = q[:, :-1].reshape(-1, self.n), q[:, 1:].reshape(-1, self.n)
        good = self.p.edges(a, b).view(len(q), -1).all(1)
        if not good.any():
            return None
        length = (q[:, 1:] - q[:, :-1]).norm(dim=-1).sum(1)
        return self.p.motion(q[torch.where(good, length, torch.inf).argmin()])


def _iterate(bundle, step, seconds, rounds, every=10, least=30):
    """Improve the paths until one is free, but give them some rounds to become smooth."""
    if not bundle.ok:
        return None
    end = time.perf_counter() + seconds
    x = bundle.x
    for i in range(1, rounds + 1):
        x = bundle.clamp(step(x, i))
        if i % every == 0 and i >= least:
            result = bundle.finished(x)
            if result or time.perf_counter() > end:
                return result
    return None


def chomp(robot, task, seed=0, seconds=5.0):
    """Gradient descent, where A inverse spreads every push smoothly over the whole path."""
    bundle = Bundle(robot, task, seed)

    def step(x, i):
        x = x.detach().requires_grad_()
        gradient, = torch.autograd.grad(bundle.collision(x).sum(), x)
        x = x.detach()
        line = bundle.whole(x)
        pull = line[:, 2:] - 2 * line[:, 1:-1] + line[:, :-2]          # towards a straight, even path
        push = bundle.Ainv @ gradient
        push = push * (0.15 / push.abs().amax((1, 2), keepdim=True).clamp(min=0.15 / 3))
        return x - push + 0.1 * pull
    return _iterate(bundle, step, seconds, 400)


def stomp(robot, task, seed=0, seconds=5.0, noisy=8):
    """No gradients: try smooth random changes of every path and follow the better ones."""
    bundle = Bundle(robot, task, seed, count=5)
    if not bundle.ok:
        return None
    root = torch.linalg.cholesky(bundle.Ainv)
    root = root / (root @ root.T).diagonal().max().sqrt()
    smooth = bundle.Ainv / bundle.Ainv.max(0).values / POINTS
    start, goal = bundle.start, bundle.goal

    def step(x, i):
        size = 0.5 * 0.99 ** i
        noise = root @ torch.randn(noisy, *x.shape, device=x.device, generator=bundle.p.generator) * size
        tries = bundle.clamp(x + noise)
        bundle.start, bundle.goal = start.repeat(noisy, 1), goal.repeat(noisy, 1)
        cost = bundle.collision(tries.flatten(0, 1)).view(noisy, len(x), -1)[..., 1:POINTS + 1]
        bundle.start, bundle.goal = start, goal
        low, high = cost.amin(0), cost.amax(0)
        weight = torch.softmax(-10 * (cost - low) / (high - low).clamp(min=1e-6), 0) * (high > 1e-6)
        change = (weight[..., None] * (tries - x)).sum(0)
        line = bundle.whole(x + smooth @ change * POINTS / 4)
        return line[:, 1:-1] + 0.1 * (line[:, 2:] - 2 * line[:, 1:-1] + line[:, :-2])
    return _iterate(bundle, step, seconds, 400)


def trajopt(robot, task, seed=0, seconds=5.0):
    """Sequential convex optimisation: linearise the distances, solve the quadratic problem, repeat with a higher penalty."""
    bundle = Bundle(robot, task, seed, count=12)
    if not bundle.ok:
        return None
    n, size = robot.n, POINTS * robot.n
    chain = 2 * torch.eye(POINTS, device=robot.device)
    chain[range(1, POINTS), range(POINTS - 1)] = chain[range(POINTS - 1), range(1, POINTS)] = -1
    hessian = torch.kron(chain, torch.eye(n, device=robot.device))       # squared length of the path
    links = [robot.sphere_link == link for link in robot.sphere_link.unique()[1:]]
    safe = 2.0 * 0.008 * robot.reach

    def gaps(q):
        centres = robot.spheres(robot.frames(q))
        world = gap_only(robot, centres, bundle.p.centre, bundle.p.half)
        return torch.stack([*(world[:, m].amin(1) for m in links), robot.self_gap(centres)], 1)

    def step(x, i):
        q = x.detach().reshape(-1, n).requires_grad_()
        g = gaps(q)
        J = torch.stack([torch.autograd.grad(g[:, k].sum(), q, retain_graph=True)[0] for k in range(g.shape[1])], 1)
        short = (safe - g.detach()).clamp(min=0)
        J = J * (short > 0)[..., None]
        weight = 10.0 * 2 ** min(i // 5, 8) / robot.reach ** 2
        H = hessian.expand(len(x), -1, -1).clone()
        blocks = (weight * J.transpose(1, 2) @ J).view(len(x), POINTS, n, n)
        for t in range(POINTS):
            H[:, t * n:t * n + n, t * n:t * n + n] += blocks[:, t]
        line = bundle.whole(x)
        slope = (2 * line[:, 1:-1] - line[:, 2:] - line[:, :-2]).reshape(-1, n) - weight * (J.transpose(1, 2) @ short[..., None])[..., 0]
        H += 0.05 * torch.eye(size, device=x.device)
        move = -torch.linalg.solve(H, slope.view(len(x), size)).view_as(x)
        return x + move * (0.3 / move.abs().amax((1, 2), keepdim=True).clamp(min=0.3))   # trust region
    return _iterate(bundle, step, seconds, 120, every=5, least=10)
