"""Tables and the figure of the README from the results of the benchmark.

    python -m playground.report results/exam.jsonl
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

from .bench import table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUMNS = [("planning", "Wait before moving, s", 3), ("duration", "Motion, s", 2), ("hand_distance", "Hand path, m", 2),
           ("joint_distance", "Joint path, rad", 1), ("acceleration_extrema", "Acceleration extrema", 0),
           ("rms_jerk", "RMS jerk, rad/s³", 0), ("top_hand_speed", "Top hand speed, m/s", 2), ("clearance", "Clearance, mm", 0)]


def common(rows):
    """Results on the tasks that every method solved: only there are times and lengths comparable."""
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by_task = {}
    for r in rows:
        if r["ok"]:
            by_task.setdefault((r["robot"], r["place"], r["task"]), {})[r["method"]] = r
    return methods, [t for t in by_task.values() if len(t) == len(methods)]


def quality(rows):
    methods, tasks = common(rows)
    lines = ["| Method | " + " | ".join(c[1] for c in COLUMNS) + " |", "| --- " * (len(COLUMNS) + 1) + "|"]
    for m in methods:
        values = [np.mean([t[m][key] for t in tasks]) * (1000 if key == "clearance" else 1) for key, _, _ in COLUMNS]
        lines.append(f"| {m} | " + " | ".join(f"{v:.{digits}f}" for v, (_, _, digits) in zip(values, COLUMNS)) + " |")
    return f"{len(tasks)} tasks that every method solved, means:\n\n" + "\n".join(lines)


def figure(rows, out):
    """Time from the question to the arrival: waiting for the plan, then moving."""
    methods, tasks = common(rows)
    wait, move = (np.array([np.mean([t[m][k] for t in tasks]) for m in methods]) for k in ("planning", "duration"))
    spread = np.array([1.96 * np.std([t[m]["planning"] + t[m]["duration"] for t in tasks]) / len(tasks) ** .5 for m in methods])
    order = np.argsort(-(wait + move))
    fig, axis = plt.subplots(figsize=(7.6, .5 * len(methods) + 1.3), dpi=150)
    y = np.arange(len(methods))
    axis.barh(y, wait[order], .6, color="#f47230", label="waiting for the plan", edgecolor="white", linewidth=1.5)
    axis.barh(y, move[order], .6, left=wait[order], color="#257de0", label="moving", edgecolor="white", linewidth=1.5)
    for i, k in enumerate(order):
        axis.text(wait[k] + move[k] + .03, i, f"{wait[k] + move[k]:.2f} s ± {spread[k]:.2f}", va="center", fontsize=9, color="#191919")
    axis.set_yticks(y, [methods[k] for k in order])
    axis.set_xlim(0, (wait + move).max() * 1.22)
    axis.set_title(f"From the question to the goal, seconds, mean of {len(tasks)} tasks", fontsize=10, loc="left")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0, colors="#666666")
    axis.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.1), ncols=2)
    fig.savefig(out, bbox_inches="tight")


def main():
    source = Path(sys.argv[1])
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for title, places in (("Random scenes and free space", ["random", "free"]), ("Wall and passage", ["wall", "passage"]),
                          ("Shelf", ["shelf"]), ("All scenes", None)):
        print(f"### {title}\n\n{table(rows, places)}\n")
    print(quality(rows))
    refused = sum(r["outcome"] == "reached" and not r["ok"] for r in rows)
    print(f"\nThe judge refused {refused} of {sum(r['outcome'] == 'reached' for r in rows)} motions.")
    figure(rows, source.with_name(source.stem + "-time.png"))


if __name__ == "__main__":
    main()
