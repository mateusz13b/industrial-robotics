# Robot arms

Ten arms as plain URDF files that load in MuJoCo without ROS. Eight of them stand in the
[National Centre of Robotics](https://nacero.sk/nase-vybavenie/) (NCR) in Bratislava.

![All arms](robots.png)

| Folder | Robot | Joints | In the NCR | Speed limits | Torque limits | Masses |
| --- | --- | --- | --- | --- | --- | --- |
| `franka_panda` | Franka Emika Panda | 7 | no | yes | yes | yes |
| `ur5e` | Universal Robots UR5e | 6 | no | yes | yes | yes |
| `ur5` | Universal Robots UR5 | 6 | yes | yes | yes | yes |
| `kuka_iiwa7` | KUKA LBR iiwa 7 R800 | 7 | yes | yes | placeholder | yes |
| `fanuc_crx25ia` | FANUC CRX-25iA (CRX-30iA model) | 6 | yes | yes | yes | yes |
| `abb_irb120` | ABB IRB 120-3/0.58 | 6 | yes | yes | no | yes |
| `abb_irb4600` | ABB IRB 4600-60/2.05 | 6 | yes, variant not named | yes | no | no |
| `schunk_lwa4p` | SCHUNK LWA 4P | 6 | yes | yes | yes | placeholder |
| `motoman_up50n` | Yaskawa Motoman UP50N-35 | 6 | yes, variant not named | yes | yes | no |
| `kuka_youbot` | KUKA youBot arm | 5 | yes | yes | yes | yes |

Acceleration and jerk limits are not part of a URDF. They have to come from the data sheets.
MuJoCo invents masses for links without any, so torques of a robot without masses mean nothing.

## Not found

No public description of exactly these NCR arms: Mitsubishi RV-20FM-D, Mitsubishi RH-6SDH,
Hyundai HX165 and the KV-01 arm of the MRVK robot. The nearest models are listed in `robots.yaml`,
but they are other robots and are not used here.

## Build and check

```bash
pip install mujoco==4.2.0 trimesh==5.2.6 pycollada==0.10.0 xacro==2.2.0 pyyaml numpy pillow
python build_robots.py          # downloads at pinned commits, about 20 seconds
python check_robots.py robots.png
```

`robots.yaml` holds the source, commit, licence and notes of every robot. The built folders are not
committed. The youBot description is GPL-3.0; the others are Apache-2.0 or BSD-3-Clause.
