"""The core against MuJoCo, which reads the same URDF with its own code."""
import mujoco
import numpy as np
import pytest
import torch

from playground import ROOT, robot, scene
from playground.env import COLLISION, DT, REACHED, ArmEnv

ROBOTS = robot.names()


def mujoco_model(name):
    model = mujoco.MjModel.from_xml_path(str(ROOT / "robots" / name / "robot.urdf"))
    return model, mujoco.MjData(model)


@pytest.mark.parametrize("name", ROBOTS)
def test_kinematics_match_mujoco(name):
    arm = robot.load(name)
    model, data = mujoco_model(name)
    q = arm.random(50, torch.Generator().manual_seed(1))
    frames = arm.frames(q).numpy()
    for i in range(len(q)):
        data.qpos[:] = q[i]
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(frames[i, 1:, :3, 3], data.xanchor, atol=1e-4 * arm.reach)


@pytest.mark.parametrize("name", ROBOTS)
def test_spheres_hold_the_collision_hulls(name):
    arm = robot.load(name)
    model, data = mujoco_model(name)
    q = arm.random(5, torch.Generator().manual_seed(2))
    centres = arm.spheres(arm.frames(q)).numpy()
    for i in range(len(q)):
        data.qpos[:] = q[i]
        mujoco.mj_kinematics(model, data)
        for g in np.flatnonzero(model.geom_contype):
            m = model.geom_dataid[g]
            a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
            points = model.mesh_vert[a:a + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            gap = np.linalg.norm(points[:, None] - centres[i], axis=-1) - arm.sphere_radius.numpy()
            assert gap.min(1).max() < 0.002 * arm.reach


@pytest.mark.parametrize("name", ROBOTS)
def test_limits_hold_for_any_action(name):
    arm = robot.load(name)
    env = ArmEnv(arm, 256)
    generator = torch.Generator().manual_seed(3)
    q, v = arm.random(256, generator), torch.zeros(256, arm.n)
    action = torch.zeros_like(q)
    for step in range(300):
        if step % 20 == 0:  # long pushes drive the joints into the ends of their range
            action = torch.rand(256, arm.n, generator=generator).mul(4).sub(2)
        new = env.next_speed(q, v, action)
        assert ((new - v).abs() <= arm.amax * DT * 1.001).all()
        assert (new.abs() <= arm.vmax * 1.001).all()
        q, v = q + (v + new) / 2 * DT, new
        assert (q >= arm.lower - 2e-3).all() and (q <= arm.upper + 2e-3).all()


def test_gap_to_a_box():
    arm = robot.load(ROBOTS[0])
    boxes = scene.from_boxes([{"centre": [1, 0, 1], "size": [.2, .2, .2]}], arm)
    points = torch.tensor([[[0.5, 0., 1.], [1., 0., 1.05], [1.4, 0.4, 1.]]])
    points = points.repeat(1, len(arm.sphere_link), 1)[:, :len(arm.sphere_link)]
    gap, direction = scene.obstacle_gap(arm, points, boxes[None])
    gap = gap + arm.sphere_radius
    assert torch.allclose(gap[0, :3], torch.tensor([0.4, -0.05, 0.18 ** .5]), atol=1e-5)
    assert torch.allclose(direction[0, 0], torch.tensor([1., 0., 0.]), atol=1e-5)


def test_gaps_to_turned_boxes_match_mujoco():
    """Random boxes at any angle against the distances of MuJoCo."""
    arm = robot.load("kuka_youbot")
    boxes = scene.random_boxes(arm, 40, 8, torch.Generator().manual_seed(0))
    boxes = boxes[boxes[..., 0] < scene.FAR / 2][:30]
    points = torch.rand(len(boxes), len(arm.sphere_link), 3, generator=torch.Generator().manual_seed(1)) * 1.2 - 0.4
    points[..., 2] += 5  # far above the floor
    boxes[:, 2] += 5
    gap, direction = scene.obstacle_gap(arm, points, boxes[:, None])
    for i, box in enumerate(boxes):
        b = scene.to_boxes(box[None])[0]
        spec = mujoco.MjSpec()
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=b["centre"], size=np.array(b["size"]) / 2, quat=np.roll(b["turn"], 1))
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001] * 3, pos=points[i, 0].tolist())
        model = spec.compile()
        data, line = mujoco.MjData(model), np.zeros(6)
        mujoco.mj_kinematics(model, data)
        true = mujoco.mj_geomDistance(model, data, 1, 0, 10, line) + 0.001
        assert abs(float(gap[i, 0] + arm.sphere_radius[0]) - true) < 2e-3
        if true > 0.01:
            assert np.dot((line[3:] - line[:3]) / np.linalg.norm(line[3:] - line[:3]), direction[i, 0]) > 0.999


@pytest.mark.parametrize("name", ROBOTS)
@pytest.mark.parametrize("place", ["random", *scene.names()])
def test_every_robot_gets_tasks_in_every_scene(name, place):
    arm = robot.load(name)
    boxes = None if place == "random" else scene.load(place, arm)
    tasks = scene.tasks(arm, 32, level=8, boxes=boxes)
    assert (scene.clearance(arm, tasks["start"], tasks["boxes"]) > 0).all()
    assert (arm.hand(arm.frames(tasks["goal_pose"])) - tasks["goal"]).norm(dim=1).max() < 1e-4


@pytest.mark.parametrize("name", ROBOTS)
def test_brake_pose_is_where_the_arm_stops(name):
    arm = robot.load(name)
    env = ArmEnv(arm, 64)
    generator = torch.Generator().manual_seed(4)
    q = (arm.lower + arm.upper) / 2 + torch.zeros(64, 1)
    v = (2 * torch.rand(64, arm.n, generator=generator) - 1) * arm.vmax * 0.9
    wanted = env.brake_pose(q, v)
    for _ in range(8):
        new = env.next_speed(q, v, torch.zeros_like(v))
        q, v = q + (v + new) / 2 * DT, new
    assert v.abs().max() < 1e-6 and (q - wanted).abs().max() < 1e-4


def test_outcomes():
    arm = robot.load(ROBOTS[0])
    tasks = scene.tasks(arm, 2, level=0)
    env = ArmEnv(arm, 2)
    tasks["start"] = tasks["goal_pose"].clone()                     # already there
    tasks["boxes"][1, 0, :3] = tasks["goal"][1]                      # a box around the hand
    env.set_tasks(torch.arange(2), tasks)
    outcome = env.step(torch.zeros(2, arm.n))[2]
    assert outcome.tolist() == [REACHED, COLLISION]


def test_new_robot_is_only_a_file(tmp_path):
    """A made-up arm with four joints works without any change in the code."""
    parts, parent = ['<robot name="made_up"><link name="l0"/>'], "l0"
    for i, axis in enumerate(["0 0 1", "0 1 0", "0 1 0", "0 1 0"], 1):
        parts.append(f'''<link name="l{i}"><collision><origin xyz="0 0 0.15"/><geometry><cylinder radius="0.03" length="0.3"/></geometry></collision></link>
          <joint name="j{i}" type="revolute"><parent link="{parent}"/><child link="l{i}"/><origin xyz="0 0 0.3"/>
          <axis xyz="{axis}"/><limit lower="-2" upper="2" velocity="2" effort="10"/></joint>''')
        parent = f"l{i}"
    path = tmp_path / "robot.urdf"
    path.write_text("".join(parts) + "</robot>")
    arm = robot.Robot(path)
    tasks = scene.tasks(arm, 16, level=4)
    env = ArmEnv(arm, 16)
    env.set_tasks(torch.arange(16), tasks)
    assert env.observe().shape == (16, env.obs_size)
    assert env.step(torch.rand(16, 4))[1].isfinite().all()
