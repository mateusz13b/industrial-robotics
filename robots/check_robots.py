"""Load every built URDF in MuJoCo and compare it with robots.yaml.

    pip install mujoco pyyaml numpy
    python check_robots.py [picture.png]
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def box(model, data, body, visual):
    """Bounding box of the meshes of one body, in the world."""
    points = []
    for g in np.flatnonzero(model.geom_bodyid == body):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or (model.geom_contype[g] == 0) != visual:
            continue
        m = model.geom_dataid[g]
        a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
        points.append(model.mesh_vert[a:a + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    return np.r_[np.vstack(points).min(0), np.vstack(points).max(0)] if points else None


def check(name, cfg):
    path = HERE / name / "robot.urdf"
    joints = [j for j in ET.parse(path).getroot().findall("joint") if j.get("type") in ("revolute", "continuous", "prismatic")]
    limits = [{k: float(v) for k, v in j.find("limit").attrib.items()} for j in joints]
    masses = [float(m.get("value")) for m in ET.parse(path).getroot().findall("link/inertial/mass")]
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    gaps = []
    for body in range(model.nbody):
        a, b = box(model, data, body, True), box(model, data, body, False)
        if a is not None and b is not None:
            gaps.append(np.abs(a - b).max())

    # Farthest the last joint gets from the axis of the first one, over random poses.
    rng, reach = np.random.default_rng(0), 0
    for _ in range(20000):
        data.qpos[:] = rng.uniform(*model.jnt_range.T)
        mujoco.mj_kinematics(model, data)
        reach = max(reach, np.linalg.norm((data.xanchor[-1] - data.xanchor[0])[:2]))

    problems = []
    if model.njnt != cfg["joints"]:
        problems.append(f"{model.njnt} joints")
    if any(l.get("velocity", 0) <= 0 or l.get("upper", 0) <= l.get("lower", 0) for l in limits):
        problems.append("position or speed limit missing")
    effort = all(l.get("effort", 0) > 0 for l in limits)
    print(f"{name:15} joints {model.njnt}  reach of last joint {reach:.3f} m  mass in URDF {sum(masses):7.2f} kg  "
          f"torque limits {'yes' if effort else 'NO '}  visual/collision gap {max(gaps, default=0) * 1000:5.1f} mm  {problems or 'ok'}")
    print("    speed", [round(l.get("velocity", 0), 2) for l in limits], " torque", [round(l.get("effort", 0), 1) for l in limits])
    return not problems


def picture(names, target):
    from PIL import Image, ImageDraw
    tiles = []
    for name in names:
        spec = mujoco.MjSpec.from_file(str(HERE / name / "robot.urdf"))
        spec.worldbody.add_light(pos=[2, -2, 4], dir=[-.4, .4, -1])
        spec.visual.headlight.ambient = [.5, .5, .5]
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[:] = np.clip(0.35, *model.jnt_range.T)
        mujoco.mj_forward(model, data)
        camera, option = mujoco.MjvCamera(), mujoco.MjvOption()
        mujoco.mjv_defaultFreeCamera(model, camera)
        camera.distance, camera.elevation = model.stat.extent * 1.9, -15
        with mujoco.Renderer(model, 360, 360) as renderer:
            renderer.update_scene(data, camera, option)
            image = Image.fromarray(renderer.render())
        ImageDraw.Draw(image).text((8, 8), name, fill="white")
        tiles.append(image)
    sheet = Image.new("RGB", (5 * 360, (len(tiles) + 4) // 5 * 360))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i % 5 * 360, i // 5 * 360))
    sheet.save(target)


if __name__ == "__main__":
    robots = yaml.safe_load((HERE / "robots.yaml").read_text(encoding="utf-8"))["robots"]
    results = [check(name, cfg) for name, cfg in robots.items()]
    if len(sys.argv) > 1:
        picture(list(robots), sys.argv[1])
    sys.exit(not all(results))
