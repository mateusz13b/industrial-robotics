"""What all planners share: free space, goal poses, edges and the last steps from a path to a motion."""
import torch

from ..retime import fastest, spline
from ..scene import clearance

RESOLUTION = 0.05  # rad between two checked poses, for the joint that moves most


class Problem:
    def __init__(self, robot, task, seed):
        self.robot, self.centre, self.half = robot, task["centre"], task["half"]
        self.start, self.goal = task["start"][0], task["goal"][0]
        self.generator = torch.Generator(robot.device).manual_seed(seed)
        # Distance to keep from obstacles; less when the start itself is closer.
        room = float(self.gap(self.start[None])[0])
        self.margin = max(min(0.008 * robot.reach, 0.8 * room), 0)

    def gap(self, q):
        flat = q.reshape(-1, self.robot.n)
        out = [clearance(self.robot, part, self.centre, self.half) for part in flat.split(4096)]
        return torch.cat(out).view(q.shape[:-1])

    def free(self, q):
        return self.gap(q) >= self.margin

    def sample(self, count):
        return self.robot.random(count, self.generator)

    def jacobian(self, frames):
        """Motion of the hand per joint (B, 3, n)."""
        r = self.robot
        hand = r.hand(frames)
        # K is the cross-product matrix of the axis, so the axis is read back from it.
        axis = torch.stack([r.K[:, 2, 1], r.K[:, 0, 2], r.K[:, 1, 0]], -1)
        axis = (frames[:, 1:, :3, :3] @ axis[..., None])[..., 0]
        return torch.cross(axis, hand[:, None] - frames[:, 1:, :3, 3], dim=-1).transpose(1, 2)

    def goals(self, count=24, tries=512):
        """Free poses whose hand is in the goal, nearest to the start first (G, n)."""
        r = self.robot
        found = []
        for round_ in range(6):
            q = self.sample(tries)
            if round_ == 0:  # some near the start: short motions are nicer
                near = self.start + 0.5 * torch.randn(tries // 4, r.n, device=q.device, generator=self.generator)
                q[:tries // 4] = near.clamp(r.lower, r.upper)
            for _ in range(40):
                frames = r.frames(q)
                error = self.goal - r.hand(frames)
                J = self.jacobian(frames)
                damped = J @ J.transpose(1, 2) + 1e-4 * r.reach ** 2 * torch.eye(3, device=q.device)
                move = (J.transpose(1, 2) @ torch.linalg.solve(damped, error[..., None]))[..., 0]
                q = (q + move.clamp(-0.4, 0.4)).clamp(r.lower, r.upper)
            good = ((r.hand(r.frames(q)) - self.goal).norm(dim=-1) < 0.003 * r.reach) & self.free(q)
            found.append(q[good])
            if sum(map(len, found)) >= count:
                break
        q = torch.cat(found)
        return q[(q - self.start).abs().max(1).values.argsort()][:count]

    def reach_along(self, a, b, longest=None):
        """How far the straight motions a to b (B, n) stay free: the last free poses and whether b was reached."""
        move = b - a
        length = move.abs().max(1).values
        if longest:
            move = move * (longest / length.clamp(min=1e-9)).clamp(max=1)[:, None]
            whole, length = length <= longest, length.clamp(max=longest)
        else:
            whole = torch.ones_like(length, dtype=torch.bool)
        steps = max(int((length.max() / RESOLUTION).ceil()), 1)
        share = torch.arange(1, steps + 1, device=a.device) / steps
        poses = a[:, None] + share[:, None] * move[:, None]
        good = self.free(poses).cumprod(1).sum(1)
        last = torch.where((good > 0)[:, None], poses[torch.arange(len(a)), (good - 1).clamp(min=0)], a)
        return last, whole & (good == steps), good > 0

    def edges(self, a, b):
        """Whether the straight motions a to b (B, n) are free."""
        steps = ((b - a).abs().max(1).values / RESOLUTION).ceil().clamp(min=1).long()
        good = torch.ones(len(a), dtype=torch.bool, device=a.device)
        # A few poses first: they already rule out most of the blocked motions.
        for part in (torch.full_like(steps, 4), steps):
            left = good.nonzero()[:, 0]
            if not len(left):
                break
            count = part[left]
            which = torch.repeat_interleave(left, count)
            first = torch.repeat_interleave(count.cumsum(0) - count, count)
            share = (torch.arange(len(which), device=a.device) - first + 1) / torch.repeat_interleave(count, count)
            good[which[~self.free(a[which] + share[:, None] * (b - a)[which])]] = False
        return good

    def shorten(self, path, rounds=40, tries=48):
        """Replace detours by straight motions while there is anything to gain."""
        for _ in range(rounds):
            part = (path[1:] - path[:-1]).norm(dim=1)
            at = torch.cat([part.new_zeros(1), part.cumsum(0)])
            if at[-1] < 1e-6:
                break
            cut = torch.rand(tries, 2, device=path.device, generator=self.generator).sort(1).values * at[-1]
            cut[0] = torch.stack([at[0], at[-1]])
            i = (torch.searchsorted(at, cut.contiguous(), right=True) - 1).clamp(0, len(part) - 1)
            points = path[i] + ((cut - at[i]) / part[i].clamp(min=1e-9))[..., None] * (path[i + 1] - path[i])
            gain = (cut[:, 1] - cut[:, 0]) - (points[:, 1] - points[:, 0]).norm(dim=1)
            gain = torch.where(self.edges(points[:, 0], points[:, 1]), gain, -1)
            best = gain.argmax()
            if gain[best] > 1e-3 * at[-1]:
                path = torch.cat([path[:i[best, 0] + 1], points[best], path[i[best, 1] + 1:]])
        return path

    def motion(self, path):
        """The same finish for every planner: cut detours, round the corners, run as fast as the limits allow."""
        path = self.shorten(path)
        longest = 0.8
        while True:
            corners = [path[:1]]
            for a, b in zip(path[:-1], path[1:]):
                n = max(int(((b - a).abs().max() / longest).ceil()), 1)
                share = torch.arange(1, n + 1, device=path.device)[:, None] / n
                corners.append(a + share * (b - a))
            corners = torch.cat(corners)
            keep = torch.cat([corners.new_ones(1, dtype=torch.bool), (corners[1:] - corners[:-1]).abs().max(1).values > 1e-5])
            corners = corners[keep]
            if len(corners) < 2:
                corners = torch.stack([path[0], path[-1]])
            # The smaller the pieces, the closer the curve follows the path, which is known to be free.
            curve = torch.as_tensor(spline(corners.cpu().numpy())[0], dtype=torch.float32, device=path.device)
            if longest < 0.06 or bool(self.free(curve).all()):
                return fastest(corners.cpu().numpy(), self.robot.vmax.cpu().numpy(), self.robot.amax.cpu().numpy())
            longest /= 2
