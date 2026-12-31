# Industrial robotics

Robot arms in simulation. Every project has a branch of its own.

| Project | What makes it different | Technologies |
| --- | --- | --- |
| [Trajectory Planning ABB](https://github.com/mateusz13b/industrial-robotics/tree/trajectory-planning-abb) | **Smooth motion from taught poses.** Poses are taught by dragging a marker in RViz; the six-joint arm then follows the edges of a workpiece with smooth speed and acceleration. | C++, ROS 2, RViz, IKFast, quintic polynomials, URDF |
| [Franka RL Experiments](https://github.com/mateusz13b/industrial-robotics/tree/franka-rl-experiments) | **Classical planners against learned ones.** Both solve the same three scenes, from free space to a passage under a hanging wall, and are compared on trajectory quality, time and robustness. | Python, PyBullet, panda-gym, Stable-Baselines3 (PPO, SAC, TD3, TQC), CHOMP, STOMP, TrajOpt, PRM, RRT-Connect |
