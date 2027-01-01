"""A robot arm built from its URDF alone: kinematics, limits and collision spheres, batched on the GPU.

Nothing here knows a robot by name. The arm must be one chain of revolute joints.
"""
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from . import ROOT

# A URDF has no acceleration limits. Assumption: every joint reaches full speed in this time.
TIME_TO_FULL_SPEED = 0.25  # s

# Spheres stick out of the links. Between two links that adds up and forbids good poses, so for
# self collision this share of it is taken off.
SELF_SHRINK = 0.5


def _origin(element):
    T = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
    return T


def _hull(element, folder):
    """Convex hull of one collision shape. MuJoCo uses hulls too, so both see the same robot."""
    shape = element.find("geometry")[0]
    if shape.tag == "mesh":
        mesh = trimesh.load(folder / shape.get("filename"), force="mesh")
        mesh.apply_scale([float(v) for v in shape.get("scale", "1 1 1").split()])
    elif shape.tag == "box":
        mesh = trimesh.creation.box([float(v) for v in shape.get("size").split()])
    elif shape.tag == "cylinder":
        mesh = trimesh.creation.cylinder(float(shape.get("radius")), float(shape.get("length")))
    else:
        mesh = trimesh.creation.icosphere(radius=float(shape.get("radius")))
    return mesh.convex_hull


def _cover(hulls, points, most=16):
    """At most `most` spheres that hold every point and stick out of the hulls as little as possible.

    A sphere around an inner point sticks out by `extra` when its radius is the depth of the point plus `extra`.
    Greedy cover for a given extra; the smallest extra that needs few enough spheres wins.
    """
    rng = np.random.default_rng(0)
    centres, depths = [], []
    for hull in hulls:
        low, high = hull.bounds
        inner = np.vstack([rng.uniform(low, high, (1500, 3)), hull.vertices[:: len(hull.vertices) // 300 + 1]])
        depth = -(inner @ hull.face_normals.T - (hull.face_normals * hull.triangles[:, 0]).sum(1)).max(1)
        centres.append(inner[depth > -1e-6])
        depths.append(depth[depth > -1e-6].clip(0))
    centres, depths = np.vstack(centres), np.concatenate(depths)
    distance = np.linalg.norm(centres[:, None] - points[None], axis=-1)

    def greedy(extra):
        holds, chosen = distance <= depths[:, None] + extra, []
        left = np.ones(len(points), bool)
        while left.any():
            if len(chosen) == most:
                return None
            gain = (holds & left).sum(1)
            best = gain.argmax()
            if gain[best] == 0:
                return None
            chosen.append(best)
            left &= ~holds[best]
        return centres[chosen], depths[chosen] + extra, np.full(len(chosen), extra)

    low, high = 0.0, float(np.linalg.norm(np.ptp(points, axis=0)))
    for _ in range(9):
        middle = (low + high) / 2
        low, high = (low, middle) if greedy(middle) else (middle, high)
    return greedy(high)


class Robot:
    def __init__(self, urdf, name=None, device="cpu"):
        root = ET.parse(urdf).getroot()
        self.name, self.device = name or root.get("name"), device
        joint_to = {j.find("child").get("link"): j for j in root.findall("joint")}
        links = {l.get("name"): l for l in root.findall("link")}
        moving = [j for j in root.findall("joint") if j.get("type") != "fixed"]
        if any(j.get("type") not in ("revolute", "continuous") for j in moving):
            raise ValueError("only revolute joints are supported")

        def up(link):
            """Nearest moving joint above a link, and the fixed transform between them."""
            T = np.eye(4)
            while link in joint_to:
                joint = joint_to[link]
                if joint.get("type") != "fixed":
                    return joint, T
                T = _origin(joint) @ T
                link = joint.find("parent").get("link")
            return None, T

        # Order the joints from the base to the hand.
        chain = [next(j for j in moving if up(j.find("parent").get("link"))[0] is None)]
        while len(chain) < len(moving):
            chain.append(next(j for j in moving if up(j.find("parent").get("link"))[0] is chain[-1]))
        self.joints = [j.get("name") for j in chain]
        self.n = len(chain)

        fixed = [up(j.find("parent").get("link"))[1] @ _origin(j) for j in chain]
        axes = [np.array([float(v) for v in j.find("axis").get("xyz").split()]) for j in chain]
        limit = lambda key, default: np.array([float(j.find("limit").get(key, default)) for j in chain])
        lower, upper = limit("lower", -np.pi), limit("upper", np.pi)

        # Hulls of every link in the frame of the moving joint above it; frame 0 is the base.
        points, hulls = [[] for _ in range(self.n + 1)], [[] for _ in range(self.n + 1)]
        for name_, link in links.items():
            joint, T = up(name_)
            for shape in link.findall("collision"):
                hull = _hull(shape, urdf.parent)
                hull.apply_transform(T @ _origin(shape))
                i = 0 if joint is None else chain.index(joint) + 1
                hulls[i].append(hull)
                points[i] += [hull.vertices[:: len(hull.vertices) // 500 + 1],
                              trimesh.sample.sample_surface(hull, 1000, seed=0)[0]]
        points = [np.vstack(p) if p else np.zeros((0, 3)) for p in points]

        # Hand: where the last joint axis leaves the last link, on the side away from the joint before.
        axis, along = axes[-1] / np.linalg.norm(axes[-1]), points[-1] @ (axes[-1] / np.linalg.norm(axes[-1]))
        before = np.linalg.inv(fixed[-1])[:3, 3]
        ends = [axis * along.min(), axis * along.max()]
        self.hand_offset = max(ends, key=lambda p: np.linalg.norm(p - before))

        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.fixed = t(fixed)
        K = np.zeros((self.n, 3, 3))
        for i, a in enumerate(axes):
            x, y, z = a / np.linalg.norm(a)
            K[i] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        self.K, self.K2 = t(K), t(K @ K)
        self.hand_local, self.down = t(self.hand_offset), t([0, 0, -1])
        self.lower, self.upper, self.vmax = t(lower), t(upper), t(limit("velocity", 0))
        self.amax = self.vmax / TIME_TO_FULL_SPEED
        # Joints that turn more than once are sampled over one turn.
        middle = (self.lower + self.upper) / 2
        wide = (self.upper - self.lower) > 2 * np.pi
        self.sample_lower = torch.where(wide, middle - np.pi, self.lower)
        self.sample_upper = torch.where(wide, middle + np.pi, self.upper)

        # Reach: farthest the hand gets from the second joint. All lengths of scenes and goals scale with it.
        q = self.random(20000, torch.Generator(device).manual_seed(0))
        frames = self.frames(q)
        self.shoulder = frames[:, min(2, self.n), :3, 3].mean(0)
        self.reach = float((self.hand(frames) - frames[:, min(2, self.n), :3, 3]).norm(dim=-1).max())

        fitted = [_cover(h, p) for h, p in zip(hulls, points) if h]
        owner = [i for i, p in enumerate(points) if len(p)]
        self.sphere_link = torch.tensor(np.repeat(owner, [len(f[1]) for f in fitted]), device=device)
        self.sphere_local = t(np.vstack([f[0] for f in fitted]))
        self.sphere_radius = t(np.concatenate([f[1] for f in fitted]))
        self.self_radius = self.sphere_radius - SELF_SHRINK * t(np.concatenate([f[2] for f in fitted]))
        # First moving link turns in place next to the floor, so only later links can hit it.
        self.floor_mask = self.sphere_link >= 2

        # Self collision: pairs of spheres on links that are not neighbours and that are not always in contact.
        a, b = torch.triu_indices(len(self.sphere_link), len(self.sphere_link), 1, device=device)
        keep = (self.sphere_link[b] - self.sphere_link[a]).abs() >= 2
        self.pair_a, self.pair_b = a[keep], b[keep]
        gap = torch.cat([self._pair_gap(self.spheres(part)) for part in frames[:8000].split(2000)])
        pair = self.sphere_link[self.pair_a] * 100 + self.sphere_link[self.pair_b]
        needed = torch.zeros(len(pair), dtype=torch.bool, device=device)
        for p in pair.unique():
            m = pair == p
            if (gap[:, m].min(1).values < 0).float().mean() > 0.95:
                gap[:, m] = torch.inf
        # Most pairs never come near each other. Only those that do, or that are ever the closest, are kept.
        needed[gap.argmin(1)] = True
        needed |= gap.min(0).values < 0.03 * self.reach
        self.pair_a, self.pair_b = self.pair_a[needed], self.pair_b[needed]

    def random(self, count, generator=None):
        u = torch.rand(count, self.n, device=self.device, generator=generator)
        return self.sample_lower + u * (self.sample_upper - self.sample_lower)

    def frames(self, q):
        """Joint angles (B, n) to the frames of base and links (B, n + 1, 4, 4)."""
        s, c = q.sin()[..., None, None], q.cos()[..., None, None]
        turn = torch.zeros(*q.shape, 4, 4, device=q.device, dtype=q.dtype)
        turn[..., :3, :3] = torch.eye(3, device=q.device) + s * self.K + (1 - c) * self.K2
        turn[..., 3, 3] = 1
        steps = self.fixed @ turn
        out = [torch.eye(4, device=q.device).expand(len(q), 4, 4)]
        for i in range(self.n):
            out.append(out[-1] @ steps[:, i])
        return torch.stack(out, 1)

    def hand(self, frames):
        return frames[:, -1, :3, :3] @ self.hand_local + frames[:, -1, :3, 3]

    def spheres(self, frames):
        T = frames[:, self.sphere_link]
        return (T[..., :3, :3] @ self.sphere_local[..., None])[..., 0] + T[..., :3, 3]

    def _pair_gap(self, centres):
        d = (centres[:, self.pair_a] - centres[:, self.pair_b]).norm(dim=-1)
        return d - self.self_radius[self.pair_a] - self.self_radius[self.pair_b]

    def self_gap(self, centres):
        """Smallest gap between two links of the robot (B,); negative means contact."""
        if not len(self.pair_a):
            return torch.full((len(centres),), 1e3, device=centres.device)
        return self._pair_gap(centres).min(1).values


@lru_cache(maxsize=32)
def load(name, device="cpu"):
    path = ROOT / "robots" / name / "robot.urdf"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run python robots/build_robots.py {name}")
    return Robot(path, name, device)


def names():
    """Every folder with a URDF is a robot."""
    return sorted(p.parent.name for p in (ROOT / "robots").glob("*/robot.urdf"))
