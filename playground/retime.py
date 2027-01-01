"""From a path to the fastest motion along it that keeps the speed and acceleration limits of every joint."""
import numpy as np

from .trajectory import Trajectory


def spline(points, per_segment=24):
    """Quadratic B-spline with the given corner points: samples of q, dq/ds, d2q/ds2 and s.

    It starts and ends exactly in the first and last point and never leaves the neighbourhood of the corners.
    """
    P = np.asarray(points, float)
    if len(P) == 2:
        P = np.insert(P, 1, P.mean(0), axis=0)
    middle = (P[:-1] + P[1:]) / 2
    q, d, dd, s = [], [], [], []
    # Straight half segments at both ends, one parabola around every inner corner.
    u = np.linspace(0, 1, per_segment // 2, endpoint=False)[:, None]
    q.append(P[0] + u * (middle[0] - P[0]))
    d.append(np.repeat([P[1] - P[0]], len(u), 0))
    dd.append(np.zeros_like(q[0]))
    s.append(u[:, 0] / 2)
    v = np.linspace(0, 1, per_segment, endpoint=False)[:, None]
    for i in range(1, len(P) - 1):
        a, b, c = middle[i - 1], P[i], middle[i]
        q.append((1 - v) ** 2 * a + 2 * v * (1 - v) * b + v ** 2 * c)
        d.append(2 * (1 - v) * (b - a) + 2 * v * (c - b))
        dd.append(np.repeat([2 * (a - 2 * b + c)], len(v), 0))
        s.append(i - 0.5 + v[:, 0])
    u = np.linspace(0, 1, per_segment // 2 + 1)[:, None]
    q.append(middle[-1] + u * (P[-1] - middle[-1]))
    d.append(np.repeat([P[-1] - P[-2]], len(u), 0))
    dd.append(np.zeros_like(q[-1]))
    s.append(len(P) - 1.5 + u[:, 0] / 2)
    return tuple(np.concatenate(x) for x in (q, d, dd, s))


def fastest(points, vmax, amax, dt=0.01, share=0.98):
    """Time-optimal motion along the spline through the corner points, at rest at both ends.

    The unknown is u = (ds/dt)^2. Every limit is linear in u and in the path acceleration a:
    |q' a + q'' u| <= amax. One pass backwards finds the largest u from which the arm can still stop, one pass
    forwards accelerates as hard as that allows. share keeps a little distance to the limits.
    """
    q, d, dd, s = spline(points)
    vmax, amax = np.asarray(vmax, float) * share, np.asarray(amax, float) * share
    step = np.diff(s)
    size = np.abs(d)
    top = np.min(np.where(size > 1e-9, vmax / np.maximum(size, 1e-9), 1e6) ** 2, axis=1)

    # Inside one piece the joint accelerations are linear in s, so holding the limits at both ends is enough. At its
    # end u has grown by 2 step a, which changes the factor of a.
    factor = np.stack([d[:-1], d[1:] + 2 * step[:, None] * dd[:-1]], 1).reshape(len(step), -1)
    curve = np.concatenate([dd[:-1], dd[:-1]], 1)
    limit = np.concatenate([amax, amax])
    flat = np.abs(factor) <= 1e-9
    bound = np.where(flat & (np.abs(curve) > 1e-9), limit / np.maximum(np.abs(curve), 1e-9), np.inf).min(1)
    top[:-1] = np.minimum(top[:-1], bound)

    def lines(i):
        """Bounds of a as lines in u: a >= low0 + low1 u and a <= high0 + high1 u."""
        m = ~flat[i]
        slope, room = -curve[i][m] / factor[i][m], limit[m] / np.abs(factor[i][m])
        return -room, slope, room, slope

    keep = np.zeros(len(s))
    for i in range(len(s) - 2, -1, -1):
        low0, low1, high0, high1 = lines(i)
        high0, high1 = np.append(high0, keep[i + 1] / (2 * step[i])), np.append(high1, -1 / (2 * step[i]))
        room, fall = high0[None] - low0[:, None], low1[:, None] - high1[None]
        keep[i] = min(top[i], np.min(np.where(fall > 1e-12, room / np.maximum(fall, 1e-12), np.inf)))
    u = np.zeros(len(s))
    for i in range(len(s) - 1):
        _, _, high0, high1 = lines(i)
        u[i + 1] = max(min(keep[i + 1], u[i] + 2 * step[i] * np.min(high0 + high1 * u[i])), 0)
    speed = np.sqrt(u)
    t = np.append(0, np.cumsum(2 * step / np.maximum(speed[:-1] + speed[1:], 1e-9)))

    count = max(int(np.ceil(t[-1] / dt)), 2)
    times = np.linspace(0, t[-1], count + 1)
    i = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(s) - 2)
    a = (u[i + 1] - u[i]) / (2 * step[i])
    passed = times - t[i]
    along = np.clip(s[i] + speed[i] * passed + a * passed ** 2 / 2, s[i], s[i + 1])
    rate = np.clip(speed[i] + a * passed, 0, None)
    part = ((along - s[i]) / step[i])[:, None]
    positions = q[i] + d[i] * (along - s[i])[:, None] + dd[i] * ((along - s[i]) ** 2)[:, None] / 2
    speeds = (d[i] + part * step[i][:, None] * dd[i]) * rate[:, None]
    speeds[0] = speeds[-1] = 0
    positions[-1] = q[-1]
    return Trajectory.from_speeds(positions, speeds, times[1])
