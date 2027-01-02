# Motion Planning and Reinforcement Learning for Franka Panda

This branch contains the practical part of a bachelor thesis focused on motion planning and reinforcement learning for the Franka Emika Panda robot in simulation.

The code compares classical planners and RL-based controllers in three benchmark environments with increasing spatial difficulty:

- `case0` - free space
- `case1` - small wall obstacle
- `case2` - high hanging wall with a lower passage

The implementation is based on `panda-gym`, `gymnasium`, `PyBullet`, and `stable-baselines3`.

![Environment overview](img/env.png)

## What is in this repository

The experiments are organized around three tasks:

1. generate trajectories with classical planning methods,
2. train RL policies for the same tasks,
3. compare trajectory quality, execution time, robustness, and stability.

The final comparison includes both:

- single-run trajectory overlays for all algorithms in one environment,
- repeated-run overlays for one trained RL policy to inspect repeatability.

## Visual overview

### Experiment 1 - Free space

This is the simplest environment and is mainly useful for revealing how different methods behave when obstacle avoidance is not the dominant factor.

![Case 0 overlay](img/case0.png)

The repeated-run plot below shows how one learned RL policy behaves across many executions in the same environment.

![Case 0 cross-run overlay](img/case0cross.png)

### Experiment 2 - Small wall

The second environment introduces a compact obstacle, which forces the robot to modify the shape of the trajectory while still leaving multiple reasonable solutions.

![Case 1 overlay](img/case1.png)

This repeated-run visualization is useful for checking whether a learned policy consistently chooses a similar avoidance pattern.

![Case 1 cross-run overlay](img/case1cross.png)

### Experiment 3 - Hanging wall with lower passage

The third environment is the most constrained one. It requires a more careful spatial maneuver and exposes the difference between fast goal-reaching behavior and mechanically smoother motion.

![Case 2 overlay](img/case2.png)

The repeated-run plot below shows how stable the learned behavior remains when the same trained policy is executed multiple times.

![Case 2 cross-run overlay](img/case2cross.png)

### Example trajectory logs

The comparison scripts also generate detailed time-series plots. A typical pair of outputs is shown below:

- joint angles over time,
- end-effector motion, speed, and acceleration over time.

These plots are used in the thesis to analyze smoothness, corrections near the goal, and dynamic behavior of a selected planner or policy.

![Joint positions example](img/ppo_joint_positions.png)
![EE motion, speed, and acceleration example](img/ppo_ee_motion_velocity_acceleration.png)

## Repository structure

All scripts are in the root folder, because they import each other.

| Scene | Classical planners | RL training | RL evaluation |
| --- | --- | --- | --- |
| `case0` - free space | `case0_chomp.py` (CHOMP-style), `case0_prm.py` (PRM) | `case0_rl_train.py` | `case0_rl_check.py` |
| `case1` - small wall | `case1_stomp.py` (STOMP-style), `case1_prm.py` (PRM) | `case1_rl_train.py` | `case1_rl_check.py` |
| `case2` - hanging wall | `case2_trajopt.py` (TrajOpt-style), `case2_rrtconnect.py` (RRT-Connect) | `case2_rl_train.py` | `case2_rl_check.py` |

- `compare.py` - trajectory metrics, 3D overlays, joint and end-effector plots
- `rl_robustness.py` - repeated runs of one trained policy
- `rl_stability.py` - repeated training with different seeds
- `img/` - images for this README
- `thesis.pdf` - the bachelor thesis

Trained models and CSV logs are not included; the scripts create them.

## Installation

```bash
git clone --single-branch --branch franka-rl-experiments \
  https://github.com/mateusz13b/industrial-robotics.git franka-rl-experiments
cd franka-rl-experiments
```

Use Python `3.10` or `3.11` in a clean virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dependencies

The main scripts in this folder rely on:

- `numpy`
- `pandas`
- `matplotlib`
- `scipy`
- `networkx`
- `scikit-learn`
- `gymnasium`
- `pybullet`
- `panda-gym`
- `stable-baselines3`
- `sb3-contrib`

## Typical workflow

### 1. Train an RL policy

Examples:

```bash
python case0_rl_train.py --algo sac --output-dir outputs/case0_sac
python case1_rl_train.py --algo ppo --save-dir outputs/case1_ppo
python case2_rl_train.py --algo td3 --save-dir outputs/case2_td3
```

Supported RL algorithms:

- `ppo`
- `sac`
- `td3`
- `tqc`

### 2. Evaluate a trained policy

Examples:

```bash
python case0_rl_check.py --algo sac --model-path outputs/case0_sac/case_0_sac_best_policy.zip
python case1_rl_check.py --algo ppo --model-path outputs/case1_ppo/case_1_ppo_best_policy.zip
python case2_rl_check.py --algo td3 --model-path outputs/case2_td3/case_2_td3_best_policy.zip
```

These scripts typically generate:

- end-effector CSV logs,
- joint-space CSV logs,
- timing information,
- trajectory plots.

### 3. Run classical planners

Examples:

```bash
python case0_chomp.py
python case0_prm.py
python case1_stomp.py
python case1_prm.py
python case2_trajopt.py
python case2_rrtconnect.py
```

Many of these scripts also support visual simulation rendering through a `--render` flag or a similar command-line option.

### 4. Compare trajectories and metrics

Examples:

```bash
python compare.py
```

As committed, `compare.py` is set up for `case2`. It reads the CSV logs of all six algorithms from the current folder (for example `case_2_td3_episode_ee.csv`) and writes figures to `outputs/`. For another scene, change `case_id` and the file names at the end of the script.

It is used to:

- overlay trajectories in 3D,
- plot joint angles, velocities, and accelerations,
- plot end-effector motion, speed, and acceleration,
- compare algorithms within the same case.

### 5. Evaluate RL robustness and stability

Examples:

```bash
python rl_robustness.py --case-id 0 --algo sac --model outputs/case0_sac/case_0_sac_best_policy.zip
python rl_stability.py --cases 0
```

`rl_stability.py` currently works only for `case0`: it passes `--case-id` and `--output-dir`, which the training scripts of `case1` and `case2` do not accept.

These scripts extend the single-run comparisons with repeated executions and cross-case analysis.

## Recommended starting point

If you want to reproduce the main workflow with the cleanest path, start with:

1. `case0_rl_train.py`
2. `case0_rl_check.py`
3. repeat the same pattern for `case1` and `case2`
4. `compare.py`

After that, move to `rl_robustness.py` and `rl_stability.py` for extended RL evaluation.

## Notes

- Output filenames usually follow the pattern `case_<id>_<algo>_<episode_tag>_<kind>.csv`.

## License

The code is released under the [MIT License](LICENSE).

## Citation

If you find this work useful, please cite the bachelor's thesis it belongs to (in Slovak):

> BOLTIAN, Matvii. *Aplikácia umelej inteligencie pri plánovaní pohybu robotických systémov*. Bachelor's thesis. Supervisor: Ing. Jakub Ivan. Bratislava: Slovak University of Technology in Bratislava, Faculty of Electrical Engineering and Information Technology, 2026. Registration number: FEI-100863-126709. Available from: [CRZP](https://opac.crzp.sk/?fn=detailBiblioForm&sid=F514B72FB7D42B760D7E2B3E5F61).

```bibtex
@thesis{boltian2026,
  author      = {Boltian, Matvii},
  title       = {Aplikácia umelej inteligencie pri plánovaní pohybu robotických systémov},
  type        = {Bachelor's thesis},
  institution = {Slovak University of Technology in Bratislava, Faculty of Electrical Engineering and Information Technology},
  location    = {Bratislava},
  year        = {2026},
  number      = {FEI-100863-126709},
  language    = {slovak},
  url         = {https://opac.crzp.sk/?fn=detailBiblioForm&sid=F514B72FB7D42B760D7E2B3E5F61}
}
```
