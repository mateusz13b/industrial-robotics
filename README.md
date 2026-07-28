<p align="center">
  <img src="./1.jpg" alt="ABB IRB 4600 trajectory simulation" width="49%">
  <img src="./2.jpg" alt="ABB IRB 4600 in RViz" width="49%">
</p>

# Smooth Trajectory Generation for ABB IRB 4600

A ROS 2 and C++ project for teaching robot poses and generating smooth trajectories for the **ABB IRB 4600** industrial manipulator.

The project combines interactive pose teaching, analytical inverse kinematics, smooth point-to-point and Cartesian motion, RViz visualization, and trajectory logging. The robot operates in a Star Wars-inspired scene containing a spacecraft mesh used as the workpiece.

> This repository was created as an academic robotics project and is intended primarily for simulation, visualization, and trajectory-generation experiments.

## Features

* ABB IRB 4600 robot model with six revolute joints
* Analytical forward and inverse kinematics using IKFast
* Interactive 6-DOF TCP pose teaching in RViz
* Automatic selection of the IK solution closest to the current configuration
* Smooth point-to-point motion using fifth-order polynomial trajectories
* Smooth Cartesian linear motion with quintic time scaling
* Continuous motion through an intermediate via point
* Automatic approach, machining, retract, and transition movements
* Finite-state machine for monitoring the current motion phase
* TCP path visualization in RViz
* Workpiece visualization from STL mesh files
* CSV logging of joint position, velocity, and acceleration
* CSV logging of the Cartesian TCP trajectory

## Motion Sequence

The automated program executes the following sequence:

1. Move from the current position to the home configuration.
2. Move from home to the approach pose of the first trajectory segment.
3. Perform a linear approach to the first machining point.
4. Follow the first linear machining edge.
5. Retract from the first edge.
6. Move through an intermediate joint-space via point.
7. Approach the second machining edge.
8. Follow the second linear machining edge.
9. Retract and return to the home configuration.

The trajectory executor publishes its current state on:

```text
/manipulator/state
```

State values:

| Value | State         | Description                           |
| ----: | ------------- | ------------------------------------- |
|     0 | `IDLE`        | Robot is waiting                      |
|     1 | `PTP`         | Point-to-point joint motion           |
|     2 | `APPROACHING` | Linear approach to the workpiece      |
|     3 | `MACHINING`   | Linear motion along the workpiece     |
|     4 | `RETRACTING`  | Linear motion away from the workpiece |
|     5 | `TRANSITION`  | Motion between machining segments     |
|   100 | `ERROR`       | Trajectory execution failed           |

## Trajectory Generation

### PTP Motion

Point-to-point trajectories are generated independently for every robot joint using fifth-order polynomials.

The boundary conditions provide zero velocity and acceleration at the beginning and end of each standard PTP movement. This produces smooth joint position, velocity, and acceleration profiles.

### PTP Through a Via Point

Transition movements are divided into two polynomial segments:

```text
start → via point → target
```

The velocity at the via point is estimated from both neighbouring trajectory segments. The same via-point velocity is then used at the end of the first polynomial and at the beginning of the second polynomial, improving continuity between the segments.

### LIN Motion

Cartesian linear trajectories interpolate the TCP position while preserving the initial tool orientation.

A quintic time-scaling function is used to provide smooth acceleration and deceleration. Analytical inverse kinematics is calculated for every sampled Cartesian pose, and the solution closest to the previous joint configuration is selected.

## Repository Structure

```text
smooth-trajectory-abb/
├── abb_irb4600_ikfast/       # Analytical FK and IK solver
├── abb_model/                # ABB IRB 4600 URDF/Xacro model and meshes
├── cv8_try/                  # Main trajectory-generation package
│   ├── config/               # Robot targets, timing and mesh parameters
│   ├── include/              # Trajectory-generation headers
│   ├── launch/               # Main ROS 2 launch file
│   ├── logs/                 # Generated trajectory logs
│   └── src/
│       ├── manipulator.cpp
│       ├── manipulator_node.cpp
│       ├── model_spawner.cpp
│       └── pose_teacher.cpp
├── ik_solver_example/        # Example usage of the IKFast solver
├── rrm_msgs/                 # Custom ROS 2 messages and services
├── rrm_sim/                  # Simple joint-level robot simulation
├── rrm_simple_robot_model/   # Additional robot model package
├── stl_modely/               # Workpiece and scene STL models
├── trajectory.txt            # Trajectory-related data
└── projekt.pdf               # Project documentation
```

## Requirements

The project requires a Linux environment with ROS 2 and the following components:

* ROS 2
* `ament_cmake`
* `colcon`
* RViz 2
* `robot_state_publisher`
* `xacro`
* ROS 2 interactive markers
* Eigen3
* A C++ compiler
* `rosdep`

Example dependency installation:

```bash
sudo apt update

sudo apt install \
  python3-colcon-common-extensions \
  python3-rosdep \
  libeigen3-dev \
  ros-$ROS_DISTRO-rviz2 \
  ros-$ROS_DISTRO-xacro \
  ros-$ROS_DISTRO-robot-state-publisher \
  ros-$ROS_DISTRO-interactive-markers
```

Make sure your ROS 2 environment is sourced:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
```

## Installation

Clone the repository:

```bash
git clone https://github.com/mateusz13b/smooth-trajectory-abb.git
cd smooth-trajectory-abb
```

The repository may contain generated files from a previous workspace. Remove them before building on another computer:

```bash
rm -rf build install log
rm -rf cv8_try/build cv8_try/install cv8_try/log
```

Install package dependencies:

```bash
rosdep update
rosdep install --from-paths . --ignore-src -r -y
```

Build the workspace:

```bash
colcon build --symlink-install
```

Source the workspace:

```bash
source install/setup.bash
```

## Configure Local Paths

Some configuration files currently contain absolute paths from the original development computer.

Before launching the project, update the following files.

### Launch-file paths

Open:

```text
cv8_try/launch/cv8_try.launch.xml
```

Replace the original paths:

```text
/home/chel/rrm_ws/src/cv8_try/config/tie.yaml
/home/chel/rrm_ws/src/cv8_try/config/params.yaml
```

with paths valid on your computer.

Alternatively, supply the configuration files as launch arguments when starting the project.

### Workpiece mesh

Open:

```text
cv8_try/config/tie.yaml
```

Update `mesh_resource`:

```yaml
mesh_resource: file:///absolute/path/to/smooth-trajectory-abb/stl_modely/tie.stl
```

The `file:///` prefix is required for an absolute local mesh path.

### CSV logs

Open:

```text
cv8_try/config/params.yaml
```

Update the log locations:

```yaml
log_path: /absolute/path/to/smooth-trajectory-abb/cv8_try/logs/cv8_try_joint_log.csv
log_tool_path: /absolute/path/to/smooth-trajectory-abb/cv8_try/logs/cv8_try_tool_log.csv
```

## Running the Project

Source ROS 2 and the local workspace:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source install/setup.bash
```

Launch the complete simulation:

```bash
ros2 launch cv8_try cv8_try.launch.xml \
  tie_params_file:="$(pwd)/cv8_try/config/tie.yaml" \
  manipulator_params_file:="$(pwd)/cv8_try/config/params.yaml"
```

The launch file starts:

* ABB IRB 4600 robot model
* Robot state publisher
* Workpiece mesh marker
* Interactive pose-teaching node
* Trajectory executor
* RViz 2

## RViz Configuration

Set the RViz fixed frame to:

```text
base_link
```

Add the following displays when they are not loaded automatically:

### Robot model

```text
Display type: RobotModel
Description topic: /robot_description
```

### Workpiece mesh

```text
Display type: Marker
Topic: /visualization_marker
```

### Executed TCP trajectory

```text
Display type: Marker
Topic: /manipulator/path
```

### Interactive pose teacher

```text
Display type: InteractiveMarkers
Update Topic: /pose_teacher/interactive_marker/update
```

The interactive marker is named:

```text
tcp_target
```

It can be translated and rotated in all six degrees of freedom.

## Teaching Robot Poses

Drag the interactive TCP marker to a desired pose in RViz.

When the mouse button is released, the nearest valid IK solution is printed in the terminal:

```text
Joints: [q1, q2, q3, q4, q5, q6]
```

Copy the resulting joint values into:

```text
cv8_try/config/params.yaml
```

Available taught configurations:

```yaml
home: [q1, q2, q3, q4, q5, q6]
t1:   [q1, q2, q3, q4, q5, q6]
t2:   [q1, q2, q3, q4, q5, q6]
t3:   [q1, q2, q3, q4, q5, q6]
t4:   [q1, q2, q3, q4, q5, q6]
tvia: [q1, q2, q3, q4, q5, q6]
```

Where:

* `home` is the initial and final robot configuration.
* `t1` is the beginning of the first machining edge.
* `t2` is the end of the first machining edge.
* `t3` is the beginning of the second machining edge.
* `t4` is the end of the second machining edge.
* `tvia` is the intermediate transition configuration.

If `t2` or `t4` is not provided, the corresponding endpoint can be calculated using `edge1` or `edge2`.

## Execute the Trajectory

After launching the project, open another terminal and source the workspace:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source install/setup.bash
```

Start the automated machining sequence:

```bash
ros2 service call /execute_machining std_srvs/srv/Trigger "{}"
```

Expected response:

```text
success: true
message: Started
```

The robot then performs the complete PTP and LIN motion sequence.

## Main Parameters

Trajectory behaviour can be configured in:

```text
cv8_try/config/params.yaml
```

Important parameters:

| Parameter               | Description                                           |
| ----------------------- | ----------------------------------------------------- |
| `dt`                    | Trajectory sampling interval in seconds               |
| `ptp_time`              | Duration of standard PTP movements                    |
| `transition_time_a_via` | Duration from the first target to the via point       |
| `transition_time_via_b` | Duration from the via point to the next target        |
| `approach_offset`       | Distance between machining and approach/retract poses |
| `v_approach`            | TCP speed during approach and retract                 |
| `v_machining`           | TCP speed during machining                            |
| `edge1`                 | First Cartesian machining-edge vector                 |
| `edge2`                 | Second Cartesian machining-edge vector                |
| `edge_in_tool_frame`    | Selects tool-frame or base-frame edge interpretation  |
| `log_joint_indices`     | Joint indices included in the CSV log                 |
| `log_path`              | Joint trajectory CSV output                           |
| `log_tool_path`         | Cartesian TCP trajectory CSV output                   |

## Generated Data

### Joint log

The joint CSV file contains:

```text
time
joint position
joint velocity
joint acceleration
```

for three selected joints.

Example header:

```text
t,q_j1,qd_j1,qdd_j1,q_j2,qd_j2,qdd_j2,q_j3,qd_j3,qdd_j3
```

### TCP log

The tool trajectory CSV contains:

```text
t,x,y,z,motion
```

The `motion` column identifies the current segment, for example:

```text
ptp
approach
machining
retract
transition
```

## Limitations

* The project currently simulates robot motion by publishing joint states.
* It is not directly connected to a physical ABB controller.
* Collision detection and collision avoidance are not included in the main trajectory executor.
* Some paths in the configuration are machine-specific and must be changed manually.
* The generated trajectories should be validated before being adapted for a physical industrial robot.

## Documentation

A more detailed project report is available here:

[Open the project report](projekt.pdf)

## Academic Purpose

This project demonstrates:

* analytical robot kinematics;
* selection of continuous inverse-kinematics solutions;
* fifth-order polynomial trajectory generation;
* Cartesian path interpolation;
* ROS 2 node and service architecture;
* interactive pose teaching;
* visualization and trajectory analysis.

It is intended for educational use, simulation, and further development of robotic trajectory-planning algorithms.
