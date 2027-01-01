# RL Playground

Pick any robot arm, any scene and any method, watch it learn and compare the trajectories.
Planners and learned policies get the robot only as its URDF, so a new robot or scene is a new file, not new code.

**Work in progress.** Done so far: ten robots, the GPU core (kinematics, collision spheres, random tasks) tested
against MuJoCo, and training with PPO, SAC, TD3 and TQC.

## Run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python robots/build_robots.py
python -m pytest -n 8
python -m playground.train --robot franka_panda --minutes 8
```

Sources and licences of the robots: [robots/README.md](robots/README.md).
