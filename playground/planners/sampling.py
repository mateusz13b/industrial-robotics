"""Planners that search with random poses: RRT-Connect and PRM."""
import time

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .problem import Problem


def rrt_connect(robot, task, seed=0, seconds=5.0):
    """Two trees, one from the start and one from all goal poses, grow towards random poses and towards each other.

    Every round grows many branches at once, because the GPU checks a thousand poses as fast as one.
    """
    end = time.perf_counter() + seconds
    p = Problem(robot, task, seed)
    goals = p.goals()
    if not len(goals):
        return None
    direct = p.edges(p.start.expand_as(goals), goals)
    if direct.any():
        return p.motion(torch.stack([p.start, goals[direct.nonzero()[0, 0]]]))
    trees = [[p.start[None], torch.full((1,), -1)], [goals, torch.full((len(goals),), -1)]]

    def grow(tree, targets, longest):
        nodes, parents = tree
        near = torch.cdist(targets, nodes).argmin(1)
        last, arrived, moved = p.reach_along(nodes[near], targets, longest)
        ids = torch.full((len(targets),), -1)
        ids[moved.cpu()] = torch.arange(int(moved.sum())) + len(nodes)
        tree[0], tree[1] = torch.cat([nodes, last[moved]]), torch.cat([parents, near[moved].cpu()])
        return last[moved], ids[moved.cpu()], arrived[moved]

    def trace(tree, i):
        path = []
        while i >= 0:
            path.append(tree[0][i])
            i = int(tree[1][i])
        return path

    a, b = 0, 1
    while time.perf_counter() < end and len(trees[0][0]) + len(trees[1][0]) < 60000:
        new, ids, _ = grow(trees[a], p.sample(48), 1.0)
        if len(new):
            _, other, met = grow(trees[b], new, None)
            # grow drops branches that did not move, so look up which new node was met by position.
            if met.any():
                k = int(other[met.cpu()][0])
                mine = int(ids[torch.cdist(trees[b][0][k][None], new)[0].argmin()])
                first, second = trace(trees[a], mine), trace(trees[b], k)
                path = first[::-1] + second if a == 0 else second[::-1] + first
                return p.motion(torch.stack(path))
        a, b = b, a
    return None


def prm(robot, task, seed=0, seconds=5.0, neighbours=10):
    """A road map of random free poses joined to their neighbours, and the shortest way through it."""
    end = time.perf_counter() + seconds
    p = Problem(robot, task, seed)
    goals = p.goals()
    if not len(goals):
        return None
    nodes = torch.cat([p.start[None], goals])
    rows, cols, costs = [], [], []
    done = 0
    while time.perf_counter() < end and len(nodes) < 20000:
        new = p.sample(512)
        nodes = torch.cat([nodes, new[p.free(new)]])
        fresh = nodes[done:]
        distance = torch.cdist(fresh, nodes)
        distance[torch.arange(len(fresh)), torch.arange(done, len(nodes))] = torch.inf
        cost, near = distance.topk(min(neighbours, len(nodes) - 1), largest=False)
        i = torch.arange(done, len(nodes), device=nodes.device)[:, None].expand_as(near).reshape(-1)
        j, cost = near.reshape(-1), cost.reshape(-1)
        good = torch.cat([p.edges(nodes[x], nodes[y]) for x, y in zip(i.split(1024), j.split(1024))])
        rows.append(i[good].cpu().numpy())
        cols.append(j[good].cpu().numpy())
        costs.append(cost[good].cpu().numpy())
        done = len(nodes)
        graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(done, done)).tocsr()
        length, before = dijkstra(graph, directed=False, indices=0, return_predecessors=True)
        best = 1 + int(length[1:len(goals) + 1].argmin())
        if np.isfinite(length[best]):
            path = [best]
            while path[-1] != 0:
                path.append(int(before[path[-1]]))
            return p.motion(nodes[path[::-1]])
    return None
