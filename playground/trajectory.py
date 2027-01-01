"""One format for every method: time, joint angles, speeds and accelerations. Nothing here knows about a user interface."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    t: np.ndarray      # (T,) seconds from 0
    q: np.ndarray      # (T, n) rad
    qd: np.ndarray     # (T, n) rad/s
    qdd: np.ndarray    # (T, n) rad/s2, constant until the next sample

    @classmethod
    def from_speeds(cls, q, qd, dt):
        """Samples of a motion whose speed changes linearly between them."""
        q, qd = np.asarray(q, float), np.asarray(qd, float)
        qdd = np.zeros_like(qd)
        qdd[:-1] = np.diff(qd, axis=0) / dt
        return cls(np.arange(len(q)) * dt, q, qd, qdd)

    @property
    def duration(self):
        return float(self.t[-1])

    def at(self, times):
        """Joint angles at any times, exact for constant acceleration between the samples."""
        times = np.clip(times, 0, self.t[-1])
        i = np.clip(np.searchsorted(self.t, times, side="right") - 1, 0, max(len(self.t) - 2, 0))
        s = (times - self.t[i])[:, None]
        return self.q[i] + self.qd[i] * s + self.qdd[i] * s * s / 2

    def to_dict(self):
        return {k: np.round(getattr(self, k), 6).tolist() for k in ("t", "q", "qd", "qdd")}

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: np.asarray(data[k], float) for k in ("t", "q", "qd", "qdd")})
