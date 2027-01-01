"""A film of rivals on the same task: the robots side by side, their joint speeds and accelerations growing below.

    python -m playground.film --methods ppo rrt_connect trajopt --robots kuka_youbot franka_panda abb_irb4600
"""
import argparse
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageFont

from . import ROOT
from . import scene as scenes
from .service import RANDOM_SCENE, Playground

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FPS, SIZE = 20, 420
COLORS = ["#338ced", "#e76624", "#00a888"]
INK, QUIET, SURFACE = "#efefef", "#9c9c9c", "#191919"


class Stage:
    """One robot in its scene, drawn by MuJoCo with the visual meshes."""

    def __init__(self, robot_name, boxes, goal, reach, color):
        spec = mujoco.MjSpec.from_file(str(ROOT / "robots" / robot_name / "robot.urdf"))
        spec.visual.global_.offwidth = spec.visual.global_.offheight = SIZE
        spec.visual.headlight.ambient = [.55] * 3
        spec.visual.headlight.diffuse = [.6] * 3
        world = spec.worldbody
        world.add_light(pos=[1, -2, 4], dir=[-.2, .4, -1], diffuse=[.5] * 3)
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[9, 9, .1], rgba=[.3, .32, .35, 1], contype=0, conaffinity=0)
        for box in boxes:
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=box["centre"], size=np.array(box["size"]) / 2,
                           quat=np.roll(box["turn"], 1), rgba=[.72, .66, .58, .55])
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=goal, size=[.025 * reach] * 3, rgba=[1, .82, .24, 1])
        self.model = spec.compile()
        rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] and self.model.geom_contype[g] == 0:
                self.model.geom_rgba[g] = [*rgb, 1] if self.model.geom_bodyid[g] % 2 else [.8, .82, .85, 1]
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, SIZE, SIZE)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat, self.camera.distance = [0, 0, .45 * reach], 3.0 * reach
        self.camera.azimuth, self.camera.elevation = 130, -22
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0

    def draw(self, q, trail):
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera, self.option)
        scene = self.renderer.scene
        for a, b in zip(trail[:-1], trail[1:]):
            if scene.ngeom < scene.maxgeom:
                geom, kind = scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE
                mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.zeros(9), np.array([1, .82, .24, 1], "f4"))
                mujoco.mjv_connector(geom, kind, .004 * self.camera.distance / 3, a, b)
                scene.ngeom += 1
        return self.renderer.render()


def graphs(motions, limits, end, width, height):
    """Highest joint speed and acceleration as shares of their limits; returns a function of time that draws them."""
    figure, axes = plt.subplots(1, 2, figsize=(width / 100, height / 100), dpi=100, facecolor=SURFACE)
    lines, curves = [], []
    for axis, key, title in zip(axes, ("qd", "qdd"), ("busiest joint: speed, % of limit", "busiest joint: acceleration, % of assumed limit")):
        axis.set_facecolor(SURFACE)
        axis.set_title(title, color=INK, fontsize=9, loc="left")
        axis.set(xlim=(0, end), ylim=(0, 112))
        axis.axhline(100, color=QUIET, ls="--", lw=1)
        axis.grid(color="#2c2c2c", lw=.7)
        axis.tick_params(colors=QUIET, labelsize=8, length=0)
        axis.spines[:].set_visible(False)
        for (name, motion), color in zip(motions, COLORS):
            curves.append((motion.t, 100 * (np.abs(getattr(motion, key)) / limits[key]).max(1)))
            lines.append(axis.plot([], [], color=color, lw=1.8, label=name)[0])
    axes[0].set_xlabel("s", color=QUIET, fontsize=8)
    figure.tight_layout()

    def draw(time):
        for line, (t, y) in zip(lines, curves):
            line.set_data(t[t <= time], y[t <= time])
        figure.canvas.draw()
        return np.asarray(figure.canvas.buffer_rgba())[..., :3]
    return draw


def part(playground, robot_name, place, methods, seed):
    """Frames of one task; none at all when a method does not solve it."""
    task = playground.random_task(robot_name, place, seed, seed)
    plans = [playground.plan(robot_name, place, m, task["start"], task["goal"], seed, seed) for m in methods]
    if len(playground.boxes(robot_name, place, seed)) < (3 if place == RANDOM_SCENE else 0) or any(p.outcome != "reached" or p.verdict != "ok" for p in plans):
        return
    arm = playground.robot(robot_name)
    boxes = playground.boxes(robot_name, place, seed)
    stages = [Stage(robot_name, boxes, task["goal"], arm.reach, c) for c, _ in zip(COLORS, plans)]
    end = max(p.trajectory.duration for p in plans)
    motions = [(m, p.trajectory) for m, p in zip(methods, plans)]
    width = SIZE * len(plans)
    plot = graphs(motions, {"qd": arm.vmax.cpu().numpy(), "qdd": arm.amax.cpu().numpy()}, end, width, 210)
    font = ImageFont.load_default(17)
    model = next(r["model"] for r in playground.robots() if r["name"] == robot_name)
    slow = 2  # half speed: the motions take about a second
    for k in range(int((end + .5) * FPS * slow)):
        time = min(k / FPS / slow, end)
        row = []
        for stage, method, plan in zip(stages, methods, plans):
            t, path = plan.trajectory.t, np.array(plan.hand_path)
            image = Image.fromarray(stage.draw(plan.trajectory.at(np.array([time]))[0], path[t <= time][::max(len(t) // 60, 1)]))
            draw = ImageDraw.Draw(image)
            draw.text((12, 10), method.upper() if method in ("ppo", "sac", "td3", "tqc") else method, fill=INK, font=font)
            total = plan.trajectory.duration
            draw.text((12, 32), f"{min(time, total):.2f} s" + ("  arrived" if time >= total else ""), fill=QUIET, font=font)
            row.append(np.asarray(image))
        bar = Image.new("RGB", (width, 34), SURFACE)
        ImageDraw.Draw(bar).text((12, 6), f"{model}, half speed", fill=INK, font=font)
        yield np.concatenate([np.asarray(bar), np.concatenate(row, 1), plot(time)])
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robots", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["ppo", "rrt_connect", "trajopt"])
    parser.add_argument("--scene", default=RANDOM_SCENE, choices=[RANDOM_SCENE, *scenes.names()])
    parser.add_argument("--seed", type=int, default=1, help="first task to try; tasks that some method fails are skipped")
    parser.add_argument("--out", type=Path, default=ROOT / "media" / "film.mp4")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True)
    playground, frames = Playground("cuda"), []
    for robot_name in args.robots:
        for seed in range(args.seed, args.seed + 30):
            clip = list(part(playground, robot_name, args.scene, args.methods, seed))
            if clip:
                print(robot_name, "task", seed, len(clip), "frames", flush=True)
                frames += clip
                break
    imageio.mimwrite(args.out, [f[:f.shape[0] // 2 * 2] for f in frames], fps=FPS, quality=8, macro_block_size=2)
    # One palette for the whole film keeps the colours of the methods.
    shrink = "fps=12,scale=840:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=200[p];[b][p]paletteuse=dither=none"
    subprocess.run([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", args.out, "-vf", shrink, args.out.with_suffix(".gif")], check=True)


if __name__ == "__main__":
    main()
