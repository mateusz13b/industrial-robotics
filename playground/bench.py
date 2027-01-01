"""Measure every method on the same tasks and let the judge decide.

    python -m playground.bench --robots kuka_youbot ur5 --tasks 20 --out runs/check.jsonl
    python -m playground.bench --exam        once, with everything frozen

Three separate sets of seeds: training uses 1000 and up, tuning 5 000 000 and up, the exam 9 000 000 and up.
A task counts only when some method or a 60 second search finds a way; tasks without one may have no solution.
"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from . import ROOT, metrics
from . import policy as policies
from . import robot as robots
from . import scene as scenes
from .env import DT, OUTCOMES, TOLERANCE
from .planners import PLANNERS
from .trajectory import Trajectory

CHECK, EXAM = 5_000_000, 9_000_000
PLACES = ["random", *scenes.names()]
PATIENCE = 60.0  # s of search before a task is called unsolvable


def boxes_of(centre, half):
    return [{"centre": c, "size": [2 * x for x in h]} for c, h in zip(centre.tolist(), half.tolist()) if c[0] < scenes.FAR / 2]


def _judge(job):
    from .check import judge_of
    name, motion, boxes, amax = job
    verdict = judge_of(name).judge(motion, boxes, amax)
    return "ok" if verdict.ok else f"{verdict.problem}: {verdict.where}"


def _search(job):
    """A long search for any way at all, on one processor core."""
    torch.set_num_threads(1)
    name, task, seed = job
    return PLANNERS["rrt_connect"](robots.load(name, "cpu"), task, seed, PATIENCE) is not None


def _delay(act, arm, task):
    """Seconds one decision of a policy takes. A policy starts to move after one decision, a planner after the whole plan."""
    policies.rollout(act, arm, task)  # warm up
    begin = time.perf_counter()
    steps = policies.rollout(act, arm, task)[1]
    return (time.perf_counter() - begin) / max(int(steps[0]), 1)


def run(robot_name, place, count, first_seed, methods, slow_count, pool, device):
    """All methods on `count` tasks; the slower planners only on the first slow_count of them."""
    arm = robots.load(robot_name, device)
    boxes = None if place == "random" else scenes.load(place, arm)
    seed = first_seed + 1000 * robots.names().index(robot_name) + PLACES.index(place)
    tasks = scenes.tasks(arm, count, scenes.MAX_BOXES, boxes, seed)
    task = lambda i: {k: v[i:i + 1] for k, v in tasks.items() if k != "goal_pose"}
    rows, motions = [], []

    def add(method, i, outcome, seconds, motion):
        rows.append({"robot": robot_name, "place": place, "task": i, "method": method, "outcome": outcome, "planning": seconds})
        motions.append(motion)

    for method in methods:
        if method in PLANNERS:
            for i in range(count if method == "rrt_connect" else min(slow_count, count)):
                begin = time.perf_counter()
                motion = PLANNERS[method](arm, task(i), i)
                add(method, i, "reached" if motion else "no_path", time.perf_counter() - begin, motion)
        elif (method, robot_name) in policies.available():
            act = policies.load(policies.path(method, robot_name), arm)
            outcome, steps, track = policies.rollout(act, arm, tasks, record=True)
            each = _delay(act, arm, task(0))
            q, qd = (torch.stack(x, 1).cpu().numpy() for x in zip(*track))
            for i in range(count):
                n = int(steps[i]) + 1
                add(method, i, OUTCOMES[int(outcome[i])], each, Trajectory.from_speeds(q[i, :n], qd[i, :n], DT))

    good = [r for r, m in zip(rows, motions) if r["outcome"] == "reached"]
    moved = [m for r, m in zip(rows, motions) if r["outcome"] == "reached"]
    amax = arm.amax.cpu().numpy()
    jobs = [(robot_name, m, boxes_of(tasks["centre"][r["task"]], tasks["half"][r["task"]]), amax) for r, m in zip(good, moved)]
    for row, motion, verdict in zip(good, moved, pool.map(_judge, jobs, chunksize=8)):
        i = row["task"]
        row |= metrics.measure(arm, motion, tasks["centre"][i], tasks["half"][i])
        end = arm.hand(arm.frames(torch.tensor(motion.q[-1:], dtype=torch.float32, device=device)))[0]
        row["goal_error"] = float((end - tasks["goal"][i]).norm()) / arm.reach
        row["judge"] = verdict
        if verdict == "ok" and row["goal_error"] > 1.05 * TOLERANCE:
            row["judge"] = "goal missed"
    for row in rows:
        row["ok"] = row.get("judge") == "ok"
    solved = {r["task"] for r in rows if r["ok"]}
    left = sorted(set(range(count)) - solved)
    searches = [(robot_name, {k: v.cpu() for k, v in task(i).items()}, 10_000 + i) for i in left]
    solved |= {i for i, found in zip(left, pool.map(_search, searches)) if found}
    for row in rows:
        row["solvable"] = row["task"] in solved
    return rows


def interval(good, count):
    """95 % Wilson interval of a share, in percent."""
    if not count:
        return float("nan"), float("nan"), float("nan")
    z, p = 1.96, good / count
    middle, spread = p + z * z / 2 / count, z * np.sqrt(p * (1 - p) / count + z * z / 4 / count ** 2)
    return 100 * p, 100 * (middle - spread) / (1 + z * z / count), 100 * (middle + spread) / (1 + z * z / count)


def table(rows, places=None):
    """Success in percent of solvable tasks, robots by methods."""
    rows = [r for r in rows if r["solvable"] and (places is None or r["place"] in places)]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = ["| Robot | " + " | ".join(methods) + " |", "| --- " * (len(methods) + 1) + "|"]
    for robot_name in dict.fromkeys(r["robot"] for r in rows):
        cells = []
        for m in methods:
            oks = [r["ok"] for r in rows if r["robot"] == robot_name and r["method"] == m]
            share, low, high = interval(sum(oks), len(oks))
            cells.append(f"{share:.0f} ({low:.0f}–{high:.0f})" if oks else "–")
        lines.append(f"| {robot_name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robots", nargs="+", default=robots.names(), choices=robots.names())
    parser.add_argument("--places", nargs="+", default=PLACES, choices=PLACES)
    parser.add_argument("--methods", nargs="+", default=[*PLANNERS, *policies.ALGORITHMS])
    parser.add_argument("--tasks", type=int, default=20, help="per robot and scene")
    parser.add_argument("--slow-tasks", type=int, default=20, help="the same for the planners other than RRT-Connect")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--exam", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "check.jsonl")
    args = parser.parse_args()
    first_seed = CHECK
    if args.exam:
        first_seed, args.out = EXAM, ROOT / "results" / "exam.jsonl"
        if args.out.exists():
            raise SystemExit("the exam has been taken; it runs once")
        if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
            raise SystemExit("commit everything before the exam")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    every = []
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as pool, args.out.open("w") as file:
        for robot_name in args.robots:
            for place in args.places:
                begin = time.time()
                rows = run(robot_name, place, args.tasks, first_seed, args.methods, args.slow_tasks, pool, args.device)
                every += rows
                for row in rows:
                    file.write(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}) + "\n")
                file.flush()
                print(f"{robot_name} {place}: {time.time() - begin:.0f} s", flush=True)
    for title, places in (("All scenes", None), ("Random scenes and free space", ["random", "free"]), ("Shelf", ["shelf"])):
        print(f"\n{title}\n\n{table(every, places)}")
    refused = [r["judge"] for r in every if r["outcome"] == "reached" and not r["ok"]]
    print(f"\nrefused by the judge: {len(refused)} of {sum(r['outcome'] == 'reached' for r in every)}", sorted(set(refused))[:12])


if __name__ == "__main__":
    main()
