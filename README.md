# RL Playground

Pick any robot arm, any scene and any method, watch it learn and compare the motions.
Nine methods get a robot only as its URDF: five planners and four learning algorithms. A new robot or scene is a new file, not new code.

<!-- film -->

**The question:** do learned policies stay faster than planners when every motion has to keep the limits of the real arm?

## What makes it different

- **Ten real arms, one code.** From the KUKA youBot (5 joints, 0.4 m) to the Motoman UP50N (2.5 m). No method contains the name of a robot or a scene: lengths are shares of the reach, speeds are shares of the limits. A test runs an arm invented for that test.
- **Policies that see obstacles.** They are trained on random scenes with random starts and goals, so they work in new scenes without more training. Each robot needs its own policy, made with the same code and settings.
- **Limits hold by construction.** Whatever a policy asks for, the joints keep their position, speed and acceleration limits. Planners get the fastest motion along their path under the same limits.
- **An independent judge.** MuJoCo checks every motion with the real collision hulls. It shares no code with the methods.

## Results

<!-- results -->

## How it works

```text
web page | command line | ROS 2 bridge          interfaces, they compute nothing
----------------- service.py ------------------  plan, compare, describe
planners | training and policies | judge         replaceable parts
------- robot, scene, task, trajectory --------  plain data, the same for all
```

| Part | File |
| --- | --- |
| Robot from its URDF: kinematics, limits, collision spheres, on the GPU | `playground/robot.py` |
| Scenes of boxes, distances, random tasks | `playground/scene.py` |
| RRT-Connect, PRM, CHOMP, STOMP, TrajOpt | `playground/planners/` |
| Fastest motion along a path under the limits | `playground/retime.py` |
| One learning environment for all robots and algorithms | `playground/env.py` |
| PPO, SAC, TD3 (Stable-Baselines3) and TQC (SB3-Contrib) | `playground/train.py` |
| Judge, metrics, benchmark, report, film | `check.py`, `metrics.py`, `bench.py`, `report.py`, `film.py` |
| Web API: FastAPI, SQLAlchemy, Alembic, WebSocket, a training queue with one process per run | `playground/api/` |
| Objects of the scene editor, covering a mesh with boxes, dropping them in MuJoCo | `playground/objects.py`, `objects/` |
| Web page: Three.js, no build step | `web/` |
| RViz through ROS 2 Jazzy | `ros2/` |

A policy sees the joints, the way to the goal, and for every link the distance and direction to the nearest obstacle. It answers 20 times a second
with the wanted speed of every joint. The goal counts as reached when braking from here ends within 2 % of the reach.

## Run

Linux or WSL, Python 3.12. A GPU makes planning fast and is needed for training.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python robots/build_robots.py                  # downloads the ten robots at pinned commits
python -m playground.api                       # http://localhost:8000, API description at /docs
```

```bash
python -m playground.train --robot ur5 --algorithm sac --minutes 8
python -m playground.bench --robots ur5 --tasks 20
ros2 launch ros2/view.launch.py                # the newest plan of the web page in RViz
OMP_NUM_THREADS=1 python -m pytest -n 8
```

**Add a robot:** put `robots/<name>/robot.urdf` with its meshes in place. It must be one chain of revolute joints.
**Add a scene:** build it in the web page (tab *Build a scene*), or put `scenes/<name>.yaml` in place, with lengths as shares of the reach.
**Add an object** to the editor: put a YAML file into `objects/`. It lists boxes in metres, or names an OBJ or STL file next to it:

```yaml
name: Barrel
color: "#3f78a8"
mass: 8            # kg, for dropping it
mesh: barrel.obj   # covered with at most 24 boxes, which is what the methods and the judge see
```

The server has no login and listens only on this computer.

## Limits

- **Acceleration limits are an assumption.** A URDF has none. Every joint reaches full speed in 0.25 s here.
- The goal is a position of the hand, without orientation: an arm with five joints cannot take every orientation.
- Motions are kinematic. Torques are not checked, because several of the sources have no masses or torque limits.
- Obstacles are boxes at any angle that do not move. A mesh is covered with boxes, so its surface is a little thicker than it looks. Nothing has run on a real robot yet.
- One training per robot and algorithm, so the tables do not show how much luck a training needs.

## Sources

Robot descriptions, commits and licences: [robots/README.md](robots/README.md). The project continues
[franka-rl-experiments](https://github.com/mateusz13b/industrial-robotics/tree/franka-rl-experiments), a bachelor's thesis.
Code: MIT. The youBot description is GPL-3.0 and is downloaded, not included.
