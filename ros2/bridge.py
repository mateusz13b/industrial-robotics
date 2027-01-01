"""Show a plan of the playground in ROS 2. Needs only ROS 2 and the running web server.

    source /opt/ros/jazzy/setup.bash
    ros2 launch ros2/view.launch.py plan:=12        RViz with the newest plan, or the given one

Topics: /robot_description, /joint_states, /scene (boxes, goal, hand path) and /joint_trajectory, the message that
the trajectory controllers of ros2_control take. This node moves no real robot.
"""
import json
import re
import urllib.request

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

PAUSE = 1.0  # s between two rounds


class Bridge(Node):
    def __init__(self):
        super().__init__("playground_bridge")
        self.server = self.declare_parameter("server", "http://localhost:8000").value
        number = self.declare_parameter("plan", 0).value
        plans = self.get("/api/plans?limit=100")
        if not number:
            number = next((p["id"] for p in plans if p["outcome"] == "reached"), None)
            if number is None:
                raise SystemExit("no plan has reached its goal yet; make one in the web page")
        self.plan = self.get(f"/api/plans/{number}")
        self.motion = self.plan["trajectory"]
        if not self.motion:
            raise SystemExit(f"plan {number} has no trajectory")
        name = self.plan["robot"]
        self.joints = self.get(f"/api/robots/{name}")["joints"]
        self.get_logger().info(f"plan {number}: {name}, {self.plan['method']}, {self.plan['duration']:.2f} s")

        kept = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)  # late listeners get the last message
        text = self.read(f"/robots/{name}/robot.urdf").decode()
        text = re.sub(r'filename="(?!package:|file:|http)', f'filename="{self.server}/robots/{name}/', text)
        self.create_publisher(String, "robot_description", kept).publish(String(data=text))
        self.create_publisher(JointTrajectory, "joint_trajectory", kept).publish(self.message())
        place = f"/api/robots/{name}/scenes/{self.plan['scene']}?seed={self.plan['scene_seed']}"
        self.base = re.search(r'<link name="([^"]+)"', text).group(1)
        self.create_publisher(MarkerArray, "scene", kept).publish(self.markers(self.get(place)))
        self.states = self.create_publisher(JointState, "joint_states", 10)
        self.begin = self.get_clock().now()
        self.create_timer(0.02, self.tick)

    def read(self, path):
        with urllib.request.urlopen(self.server + path, timeout=10) as response:
            return response.read()

    def get(self, path):
        return json.loads(self.read(path))

    def message(self):
        message = JointTrajectory(joint_names=self.joints)
        for t, q, qd, qdd in zip(*(self.motion[k] for k in ("t", "q", "qd", "qdd"))):
            stamp = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            message.points.append(JointTrajectoryPoint(positions=q, velocities=qd, accelerations=qdd, time_from_start=stamp))
        return message

    def markers(self, boxes):
        def marker(kind, colour, size):
            m = Marker(type=kind, id=len(out.markers), color=ColorRGBA(**dict(zip("rgba", colour))))
            m.header.frame_id = self.base
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = map(float, size)
            out.markers.append(m)
            return m

        place = lambda m, p: (setattr(m.pose.position, "x", p[0]), setattr(m.pose.position, "y", p[1]), setattr(m.pose.position, "z", p[2]))
        out = MarkerArray()
        for box in boxes:
            cube = marker(Marker.CUBE, (0.54, 0.5, 0.45, 0.6), box["size"])
            place(cube, box["centre"])
            turn = cube.pose.orientation
            turn.x, turn.y, turn.z, turn.w = box["turn"]
        place(marker(Marker.SPHERE, (1.0, 0.82, 0.24, 1.0), (0.04, 0.04, 0.04)), self.plan["goal"])
        line = marker(Marker.LINE_STRIP, (0.2, 0.55, 0.93, 1.0), (0.005, 0, 0))
        line.points = [Point(x=x, y=y, z=z) for x, y, z in self.plan["hand_path"]]
        return out

    def tick(self):
        now = self.get_clock().now()
        t = ((now - self.begin).nanoseconds / 1e9) % (self.motion["t"][-1] + PAUSE)
        times = self.motion["t"]
        i = next((k for k, x in enumerate(times) if x > t), len(times)) - 1
        q = self.motion["q"][i]
        if i < len(times) - 1:
            share = (t - times[i]) / (times[i + 1] - times[i])
            q = [a + share * (b - a) for a, b in zip(q, self.motion["q"][i + 1])]
        message = JointState(name=self.joints, position=q, velocity=self.motion["qd"][i])
        message.header.stamp = now.to_msg()
        self.states.publish(message)


def main():
    rclpy.init()
    try:
        rclpy.spin(Bridge())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
