"""The judge: MuJoCo with the real collision hulls and the limits of the URDF. Shares no code with the methods."""
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np

from . import ROOT

STEP = 0.005  # s between two looks


@dataclass
class Verdict:
    ok: bool
    problem: str | None = None     # collision, position, speed or acceleration
    where: str | None = None       # links or joint
    time: float | None = None


class Judge:
    def __init__(self, robot_name):
        self.urdf = ROOT / "robots" / robot_name / "robot.urdf"
        self.model, self.data = self._compile([])
        bodies = [i for i in range(self.model.nbody) if self.model.body_jntnum[i]]
        self.order = {b: i + 1 for i, b in enumerate(bodies)}  # 0: the base
        # Hulls of some links always overlap although the real parts do not touch. Those pairs say nothing.
        rng, seen = np.random.default_rng(0), {}
        for _ in range(200):
            for pair in set(self._contacts(self.model, self.data, rng.uniform(*self.model.jnt_range.T))):
                seen[pair] = seen.get(pair, 0) + 1
        self.ignored = {pair for pair, n in seen.items() if n > 190}

    def _compile(self, boxes):
        spec = mujoco.MjSpec.from_file(str(self.urdf))
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, .1])
        for i, box in enumerate(boxes):
            spec.worldbody.add_geom(name=f"box {i + 1}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=box["centre"], size=np.array(box["size"]) / 2,
                                    quat=np.roll(box.get("turn") or [0, 0, 0, 1], 1))
        model = spec.compile()
        # MuJoCo pulls contacts ahead of time by a margin; only real overlap counts here.
        model.geom_margin[:] = 0
        return model, mujoco.MjData(model)

    def _contacts(self, model, data, q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        for contact in data.contact[:data.ncon]:
            if contact.dist >= 0:
                continue
            names, links = [], []
            for g in contact.geom:
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if name == "floor" or name.startswith("box "):
                    names.append(name)
                else:
                    links.append(self.order.get(int(model.geom_bodyid[g]), 0))
            if names == ["floor"] and links[0] >= 2 or names and names != ["floor"] and links:
                yield names[0], links[0]
            elif not names and abs(links[0] - links[1]) >= 2:
                yield tuple(sorted(links))

    def judge(self, trajectory, boxes, amax):
        """boxes: [{"centre", "size", "turn"}] in metres. amax: assumed limits, because a URDF has none."""
        joints = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]
        low, high = self.model.jnt_range.T
        for name, values, bottom, top in (("position", trajectory.q, low, high),
                                          ("speed", trajectory.qd, -self.speed_limits(), self.speed_limits()),
                                          ("acceleration", trajectory.qdd, -np.asarray(amax), np.asarray(amax))):
            slack = 0.005 * (top - bottom)
            broken = np.argwhere((values < bottom - slack) | (values > top + slack))
            if len(broken):
                i, j = broken[0]
                return Verdict(False, name, joints[j], float(trajectory.t[i]))
        model, data = self._compile(boxes)
        times = np.linspace(0, trajectory.duration, int(trajectory.duration / STEP) + 2)
        for time, q in zip(times, trajectory.at(times)):
            for pair in self._contacts(model, data, q):
                if pair not in self.ignored:
                    label = [p if isinstance(p, str) else f"link {p}" for p in pair]
                    return Verdict(False, "collision", " and ".join(label), float(time))
        return Verdict(True)

    @lru_cache(maxsize=1)  # noqa: B019, one judge per robot lives as long as the program
    def speed_limits(self):
        import xml.etree.ElementTree as ET
        speed = {j.get("name"): float(j.find("limit").get("velocity")) for j in ET.parse(self.urdf).getroot().findall("joint")
                 if j.find("limit") is not None and j.get("type") != "fixed"}
        return np.array([speed[mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)] for i in range(self.model.njnt)])


@lru_cache(maxsize=32)
def judge_of(robot_name):
    return Judge(robot_name)
