"""Planners: functions (robot, task, seed, seconds) -> Trajectory or None. A task is a dict of tensors of one scene."""
from .optimising import chomp, stomp, trajopt
from .sampling import prm, rrt_connect

PLANNERS = {"rrt_connect": rrt_connect, "prm": prm, "chomp": chomp, "stomp": stomp, "trajopt": trajopt}
