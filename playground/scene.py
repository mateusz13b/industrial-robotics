"""Scenes of boxes on a floor, and random tasks in them. All lengths are shares of the reach of the robot."""
import torch
import yaml

from . import ROOT

MAX_BOXES = 8
FAR = 1e3  # where unused boxes are parked


def names():
    return sorted(p.stem for p in (ROOT / "scenes").glob("*.yaml"))


def load(name, robot):
    """Boxes of a scene file for this robot: centres and half sizes in metres (M, 3)."""
    boxes = (yaml.safe_load((ROOT / "scenes" / f"{name}.yaml").read_text()) or {}).get("boxes") or []
    return from_boxes(boxes, robot)


def from_boxes(boxes, robot):
    if len(boxes) > MAX_BOXES:
        raise ValueError(f"at most {MAX_BOXES} boxes")
    centre, half = torch.full((MAX_BOXES, 3), FAR), torch.full((MAX_BOXES, 3), 0.1)
    for i, box in enumerate(boxes):
        centre[i] = torch.tensor(box["centre"], dtype=torch.float32) * robot.reach
        half[i] = torch.tensor(box["size"], dtype=torch.float32) * robot.reach / 2
    return centre.to(robot.device), half.to(robot.device)


def random_boxes(robot, count, level, generator):
    """count scenes with 0 to level boxes each, around the robot but clear of its base."""
    u = lambda *s: torch.rand(*s, device=robot.device, generator=generator)
    shape = (count, MAX_BOXES)
    angle, radius = u(*shape) * 2 * torch.pi, 0.35 + 0.6 * u(*shape)
    centre = torch.stack([angle.cos() * radius, angle.sin() * radius, u(*shape)], -1) * robot.reach
    half = (0.03 + 0.15 * u(*shape, 3)) * robot.reach
    # The base and the first link turn inside a cylinder; a box that touches it is not used.
    still = robot.sphere_link <= 1
    q = robot.random(64, torch.Generator(robot.device).manual_seed(0))
    body = robot.spheres(robot.frames(q))[:, still]
    base_radius = (body[..., :2].norm(dim=-1) + robot.sphere_radius[still]).max()
    nearest = (centre[..., :2].abs() - half[..., :2]).clamp(min=0).norm(dim=-1)
    wanted = (u(count, 1) * (level + 1)).floor()
    used = (torch.arange(MAX_BOXES, device=robot.device) < wanted) & (nearest > base_radius)
    return torch.where(used[..., None], centre, torch.full_like(centre, FAR)), half


def gap_only(robot, centres, box_centre, box_half):
    """Gap from every sphere to its nearest obstacle (B, S)."""
    over = (centres[:, :, None] - box_centre[:, None]).abs() - box_half[:, None]
    gap = (over.clamp(min=0).square().sum(-1).sqrt() + over.amax(-1).clamp(max=0)).amin(-1)
    return torch.where(robot.floor_mask, torch.minimum(gap, centres[..., 2]), gap) - robot.sphere_radius


def obstacle_gap(robot, centres, box_centre, box_half):
    """Gap from every sphere to its nearest obstacle (B, S) and the direction to it (B, S, 3)."""
    offset = centres[:, :, None] - box_centre[:, None]
    over = offset.abs() - box_half[:, None]
    outside = over.clamp(min=0)
    distance = outside.norm(dim=-1)
    gap = distance + over.max(-1).values.clamp(max=0)
    gap, box = gap.min(-1)
    pick = box[..., None, None].expand(-1, -1, 1, 3)
    to_box = (-outside * offset.sign()).gather(2, pick)[:, :, 0]
    direction = to_box / to_box.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    floor = torch.where(robot.floor_mask, centres[..., 2], torch.full_like(gap, FAR))
    lower = floor < gap
    down = torch.tensor([0., 0., -1.], device=centres.device)
    return torch.where(lower, floor, gap) - robot.sphere_radius, torch.where(lower[..., None], down, direction)


def clearance(robot, q, box_centre, box_half):
    """Smallest gap of the whole robot to obstacles, floor and itself (B,)."""
    centres = robot.spheres(robot.frames(q))
    return torch.minimum(gap_only(robot, centres, box_centre, box_half).min(1).values, robot.self_gap(centres))


def _free(robot, box_centre, box_half, generator, margin, tries=40):
    """One collision-free pose per scene, and whether it was found."""
    count = len(box_centre)
    q = robot.random(count, generator)
    todo = torch.arange(count, device=robot.device)
    for _ in range(tries):
        bad = clearance(robot, q[todo], box_centre[todo], box_half[todo]) < margin
        todo = todo[bad]
        if not len(todo):
            break
        q[todo] = robot.random(len(todo), generator)
    found = clearance(robot, q, box_centre, box_half) >= margin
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
        if boxes is None:
            centre, half = random_boxes(robot, batch, level, generator)
        else:
            centre, half = (b.expand(batch, -1, -1) for b in boxes)
        start, ok1 = _free(robot, centre, half, generator, margin)
        end, ok2 = _free(robot, centre, half, generator, margin)
        goal = robot.hand(robot.frames(end))
        far = (goal - robot.hand(robot.frames(start))).norm(dim=-1) > 0.2 * robot.reach
        keep = ok1 & ok2 & far
        if not keep.any() and have == 0 and boxes is not None:
            raise ValueError("no free start and goal in this scene")
        parts.append([x[keep] for x in (centre, half, start, goal, end)])
        have += int(keep.sum())
    centre, half, start, goal, end = (torch.cat(p)[:count] for p in zip(*parts))
    return {"centre": centre, "half": half, "start": start, "goal": goal, "goal_pose": end}
