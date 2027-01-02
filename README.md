# Industrial robotics

<p align="center">
  <img alt="C++14" src="https://img.shields.io/badge/C++-14-8aadf4?style=for-the-badge&labelColor=363a4f&logo=cplusplus&logoColor=white">
  <img alt="Python 3" src="https://img.shields.io/badge/Python-3-a6da95?style=for-the-badge&labelColor=363a4f&logo=python&logoColor=white">
  <img alt="ROS 2 and RViz" src="https://img.shields.io/badge/ROS_2-RViz-b7bdf8?style=for-the-badge&labelColor=363a4f&logo=ros&logoColor=white">
  <img alt="PyTorch reinforcement learning" src="https://img.shields.io/badge/PyTorch-RL-f5a97f?style=for-the-badge&labelColor=363a4f&logo=pytorch&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/mateusz13b/industrial-robotics?style=for-the-badge&labelColor=363a4f&color=c6a0f6"></a>
</p>

Robot arms in simulation. Every project has a branch of its own.

| Project | What makes it different | Technologies |
| --- | --- | --- |
| [Trajectory Planning ABB](https://github.com/mateusz13b/industrial-robotics/tree/trajectory-planning-abb) | **Smooth motion from taught poses.** Poses are taught by dragging a marker in RViz; the six-joint arm then follows the edges of a workpiece with smooth speed and acceleration. | C++, ROS 2, RViz, IKFast, quintic polynomials, URDF |
| [Franka RL Experiments](https://github.com/mateusz13b/industrial-robotics/tree/franka-rl-experiments) | **Classical planners against learned ones.** Both solve the same three scenes, from free space to a passage under a hanging wall, and are compared on trajectory quality, time and robustness. | Python, PyBullet, panda-gym, Stable-Baselines3 (PPO, SAC, TD3, TQC), CHOMP, STOMP, TrajOpt, PRM, RRT-Connect |
| [RL Playground](https://github.com/mateusz13b/industrial-robotics/tree/rl-playground) | **Any arm, any scene, any method.** Five planners and four learning algorithms get a robot only as its URDF, so a new robot or scene is a new file, not new code. Ten real arms, from the KUKA youBot to the Motoman UP50N, share one code; learned policies see obstacles and keep the joint limits by construction, and MuJoCo judges every motion independently. Scenes are built and motions compared on a web page. It continues Franka RL Experiments. | Python, PyTorch, Stable-Baselines3 (PPO, SAC, TD3, TQC), MuJoCo, RRT-Connect, PRM, CHOMP, STOMP, TrajOpt, FastAPI, Three.js, ROS 2 Jazzy, URDF |
