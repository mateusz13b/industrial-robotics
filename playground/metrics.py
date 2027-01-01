"""Numbers that describe one motion. The first four are those of the bachelor's thesis."""
import numpy as np
import torch

from .scene import clearance

DT = 0.01  # s; every method is measured on the same time grid


def measure(robot, trajectory, centre=None, half=None):
    """centre, half: boxes of the scene (M, 3), to measure the clearance."""
    count = max(int(round(trajectory.duration / DT)), 2)
    times = np.linspace(0, trajectory.duration, count + 1)
    step = times[1]
    q = trajectory.at(times)
    speed = np.diff(q, axis=0) / step
    acceleration = np.diff(np.concatenate([np.zeros((1, q.shape[1])), speed, np.zeros((1, q.shape[1]))]), axis=0) / step
    jerk = np.diff(acceleration, axis=0) / step
    poses = torch.tensor(q, dtype=torch.float32, device=robot.device)
    hand = robot.hand(robot.frames(poses)).cpu().numpy()
    moved = np.linalg.norm(np.diff(hand, axis=0), axis=1)
    result = {
        "hand_distance": float(moved.sum()),                                                   # m
        "joint_distance": float(np.abs(np.diff(q, axis=0)).sum()),                             # rad
        "duration": trajectory.duration,                                                       # s
        "acceleration_extrema": int(sum(_extrema(a) for a in acceleration.T)),
        "rms_jerk": float(np.sqrt((jerk ** 2).mean())),                                        # rad/s3
        "top_hand_speed": float(moved.max() / step),                                           # m/s
        "speed_share": float((np.abs(speed) / robot.vmax.cpu().numpy()).max()),                # of the limit
        "acceleration_share": float((np.abs(trajectory.qdd) / robot.amax.cpu().numpy()).max()),
    }
    if centre is not None:
        n = len(poses)
        gap = clearance(robot, poses, centre.expand(n, -1, -1), half.expand(n, -1, -1))
        result["clearance"] = float(gap.min())                                                 # m, by the spheres
    return result


def _extrema(a, threshold=0.02):
    """Turning points of one acceleration curve; changes below 2 % of its range are noise, not turning points."""
    span = np.ptp(a) * threshold
    if span < 1e-6:
        return 0
    count, direction, last = 0, 0, a[0]
    for value in a[1:]:
        if abs(value - last) < span:
            continue
        now = 1 if value > last else -1
        count += direction not in (0, now)
        direction, last = now, value
    return count
