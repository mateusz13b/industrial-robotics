import urllib.request
import json
import re
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent


def nodes(context):
    server, plan = context.launch_configurations["server"], int(context.launch_configurations["plan"])
    read = lambda path: urllib.request.urlopen(server + path, timeout=10).read()
    if not plan:
        plan = next(p["id"] for p in json.loads(read("/api/plans?limit=100")) if p["outcome"] == "reached")
    name = json.loads(read(f"/api/plans/{plan}"))["robot"]
    urdf = re.sub(r'filename="(?!package:|file:|http)', f'filename="{server}/robots/{name}/', read(f"/robots/{name}/robot.urdf").decode())
    base = re.search(r'<link name="([^"]+)"', urdf).group(1)
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[{"robot_description": urdf}]),
        Node(executable=str(HERE / "bridge.py"), prefix="python3", parameters=[{"server": server, "plan": plan}], output="screen"),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(HERE / "view.rviz"), "-f", base]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("server", default_value="http://localhost:8000"),
        DeclareLaunchArgument("plan", default_value="0", description="0: the newest plan that reached its goal"),
        OpaqueFunction(function=nodes),
    ])
