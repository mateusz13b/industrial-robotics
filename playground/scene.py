"""Scenes of boxes on a floor, and random tasks in them.

Boxes of a scene are one tensor (M, 15) in metres: centre, half sizes, and the rotation matrix row by row. Scene files and
random scenes give lengths as shares of the reach of the robot.
"""
import torch
import yaml
from scipy.spatial.transform import Rotation

from . import ROOT

RANDOM_BOXES = 8
FAR = 1e3  # where unused boxes are parked


def names():
    return sorted(p.stem for p in (ROOT / "scenes").glob("*.yaml"))


def load(name, robot):
    """Boxes of a scene file for this robot (M, 15)."""
    boxes = (yaml.safe_load((ROOT / "scenes" / f"{name}.yaml").read_text()) or {}).get("boxes") or []
    return from_boxes(boxes, robot, robot.reach)


def from_boxes(boxes, robot, scale=1.0):
    """boxes: [{"centre", "size", "turn"}]; turn is a quaternion x, y, z, w and may be left out."""
    rows = [[*(scale * v for v in box["centre"]), *(scale * v / 2 for v in box["size"]),
             *Rotation.from_quat(box.get("turn") or [0, 0, 0, 1]).as_matrix().ravel()] for box in boxes]
    # An empty scene still has one box, far away, so that nothing has to care.
    rows = rows or [[FAR] * 3 + [0.1] * 3 + [1, 0, 0, 0, 1, 0, 0, 0, 1]]
    return torch.tensor(rows, dtype=torch.float32, device=robot.device)


def to_boxes(boxes):
    """The other way round, without the parked ones."""
    boxes = boxes[boxes[:, 0] < FAR / 2].double().cpu().numpy()
    return [{"centre": b[:3].tolist(), "size": (2 * b[3:6]).tolist(), "turn": Rotation.from_matrix(b[6:].reshape(3, 3)).as_quat().tolist()}
            for b in boxes]


def _overlap(points, boxes):
    """Points (B, S, 3) in the frames of boxes (B, M, 15): how far outside of each side they are, and on which side (B, S, M, 3)."""
    offset = points[:, :, None] - boxes[:, None, :, :3]
    offset = torch.einsum("bsmi,bmij->bsmj", offset, boxes[..., 6:].unflatten(-1, (3, 3)))
    return offset.abs() - boxes[:, None, :, 3:6], offset.sign()


def _gaps(over):
    return over.clamp(min=0).square().sum(-1).sqrt() + over.amax(-1).clamp(max=0)


def random_boxes(robot, count, level, generator):
    """count scenes with 0 to level boxes each, turned at random, around the robot but clear of its base (count, 8, 15)."""
    u = lambda *s: torch.rand(*s, device=robot.device, generator=generator)
    shape = (count, RANDOM_BOXES)
    angle, radius = u(*shape) * 2 * torch.pi, 0.35 + 0.6 * u(*shape)
    centre = torch.stack([angle.cos() * radius, angle.sin() * radius, u(*shape)], -1) * robot.reach
    half = (0.03 + 0.15 * u(*shape, 3)) * robot.reach
    # Most things stand upright and are turned about the vertical; every fourth one lies at any angle.
    yaw = u(*shape) * torch.pi
    zero = torch.zeros_like(yaw)
    upright = torch.stack([zero, zero, yaw.sin(), yaw.cos()], -1)
    tilted = torch.randn(*shape, 4, device=robot.device, generator=generator)
    quaternion = torch.where((u(*shape) < 0.25)[..., None], tilted / tilted.norm(dim=-1, keepdim=True), upright)
    x, y, z, w = quaternion.unbind(-1)
    turn = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    boxes = torch.cat([centre, half, turn], -1)
    # The base and the first link turn inside a cylinder; a box that touches it is not used.
    still = robot.sphere_link <= 1
    q = robot.random(64, torch.Generator(robot.device).manual_seed(0))
    body = robot.spheres(robot.frames(q))[:, still]
    base_radius = (body[..., :2].norm(dim=-1) + robot.sphere_radius[still]).max()
    top = (body[..., 2] + robot.sphere_radius[still]).max()
    axis = torch.zeros(16, 3, device=robot.device)
    axis[:, 2] = torch.linspace(0, float(top), 16)
    nearest = _gaps(_overlap(axis.expand(count, -1, -1), boxes)[0]).amin(1)
    wanted = (u(count, 1) * (level + 1)).floor()
    used = (torch.arange(RANDOM_BOXES, device=robot.device) < wanted) & (nearest > base_radius)
    boxes[..., :3] = torch.where(used[..., None], centre, torch.full_like(centre, FAR))
    return boxes


def gap_only(robot, centres, boxes):
    """Gap from every sphere to its nearest obstacle (B, S). boxes (B, M, 15)."""
    gap = _gaps(_overlap(centres, boxes)[0]).amin(-1)
    return torch.where(robot.floor_mask, torch.minimum(gap, centres[..., 2]), gap) - robot.sphere_radius


def obstacle_gap(robot, centres, boxes):
    """Gap from every sphere to its nearest obstacle (B, S) and the direction to it (B, S, 3)."""
    over, side = _overlap(centres, boxes)
    gap, box = _gaps(over).min(-1)
    to_box = (-over.clamp(min=0) * side).gather(2, box[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
    turn = boxes[..., 6:].gather(1, box[..., None].expand(-1, -1, 9)).unflatten(-1, (3, 3))
    to_box = (turn @ to_box[..., None])[..., 0]
    direction = to_box / to_box.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    floor = torch.where(robot.floor_mask, centres[..., 2], torch.full_like(gap, FAR))
    lower = floor < gap
    return torch.where(lower, floor, gap) - robot.sphere_radius, torch.where(lower[..., None], robot.down, direction)


def clearance(robot, q, boxes):
    """Smallest gap of the whole robot to obstacles, floor and itself (B,)."""
    centres = robot.spheres(robot.frames(q))
    return torch.minimum(gap_only(robot, centres, boxes).min(1).values, robot.self_gap(centres))


def _free(robot, boxes, generator, margin, tries=40):
    """One collision-free pose per scene, and whether it was found."""
    count = len(boxes)
    q = robot.random(count, generator)
    todo = torch.arange(count, device=robot.device)
    for _ in range(tries):
        bad = clearance(robot, q[todo], boxes[todo]) < margin
        todo = todo[bad]
        if not len(todo):
            break
        q[todo] = robot.random(len(todo), generator)
    found = clearance(robot, q, boxes) >= margin
    return q, found


def tasks(robot, count, level=0, boxes=None, seed=0):
    """Random tasks: scene, start pose, and a goal for the hand that some free pose reaches.

    boxes fixes the scene; otherwise scenes are random with up to level boxes.
    Whether a free path exists is not checked here.
    """
    generator = torch.Generator(robot.device).manual_seed(seed)
    parts, have, margin = [], 0, 0.01 * robot.reach
    while have < count:
        batch = min(max(2 * (count - have), 64), 4096)  # bounded, to save GPU memory
        place = random_boxes(robot, batch, level, generator) if boxes is None else boxes.expand(batch, -1, -1)
        start, ok1 = _free(robot, place, generator, margin)
        end, ok2 = _free(robot, place, generator, margin)
        goal = robot.hand(robot.frames(end))
        far = (goal - robot.hand(robot.frames(start))).norm(dim=-1) > 0.2 * robot.reach
        keep = ok1 & ok2 & far
        if not keep.any() and have == 0 and boxes is not None:
            raise ValueError("no free start and goal in this scene")
        parts.append([x[keep] for x in (place, start, goal, end)])
        have += int(keep.sum())
    place, start, goal, end = (torch.cat(p)[:count] for p in zip(*parts))
    return {"boxes": place, "start": start, "goal": goal, "goal_pose": end}
