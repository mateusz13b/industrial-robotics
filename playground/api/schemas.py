"""What goes in and out over HTTP."""
import math
from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from ..train import SETTINGS


def _finite(value):
    if not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value


def _algorithm(value):
    if value not in SETTINGS:
        raise ValueError(f"must be one of {', '.join(SETTINGS)}")
    return value


Number = Annotated[float, AfterValidator(_finite)]
Point = Annotated[list[Number], Field(min_length=3, max_length=3)]
Name = Annotated[str, Field(pattern=r"^[a-z0-9_]{1,64}$")]
Seed = Annotated[int, Field(ge=0, lt=2 ** 31)]


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RobotOut(Out):
    name: str
    model: str
    note: str | None


class Spheres(Out):
    link: list[int]
    centre: list[list[float]]
    radius: list[float]


class RobotDetails(Out):
    name: str
    joints: list[str]
    reach: float
    lower: list[float]
    upper: list[float]
    max_speed: list[float]
    max_acceleration: list[float]
    spheres: Spheres


class MethodOut(Out):
    name: str
    kind: str


class Box(Out):
    centre: list[float]
    size: list[float]
    turn: list[float]   # quaternion x, y, z, w


class TaskIn(BaseModel):
    robot: Name
    scene: Name
    scene_seed: Seed = 0
    seed: Seed = 0


class TaskOut(Out):
    start: list[float]
    goal: list[float]


class PlanIn(TaskIn):
    method: Name
    start: Annotated[list[Number], Field(min_length=1, max_length=16)]
    goal: Point


class PlanSummary(Out):
    id: int
    created_at: datetime
    robot: str
    scene: str
    scene_seed: int
    method: str
    seed: int
    outcome: str
    planning_seconds: float
    duration: float | None
    goal_error: float | None
    verdict: str | None
    metrics: dict[str, float] | None


class TrajectoryOut(Out):
    t: list[float]
    q: list[list[float]]
    qd: list[list[float]]
    qdd: list[list[float]]


class PlanOut(PlanSummary):
    start: list[float]
    goal: list[float]
    trajectory: TrajectoryOut | None
    hand_path: list[list[float]] | None


class PreviewIn(BaseModel):
    """A task to try with the newest checkpoint of a run."""
    scene: Name = "random"
    scene_seed: Seed = 0
    seed: Seed = 0


class PreviewOut(Out):
    boxes: list[Box]
    goal: list[float]
    outcome: str
    trajectory: TrajectoryOut
    hand_path: list[list[float]]


class RunIn(BaseModel):
    robot: Name
    algorithm: Annotated[str, AfterValidator(_algorithm)]
    scene: Name = "random"
    minutes: Annotated[float, Field(gt=0, le=240)] = 10
    seed: Seed = 0


class RunOut(Out):
    id: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    robot: str
    scene: str
    algorithm: str
    minutes: float
    seed: int
    status: str
    error: str | None


class ProgressOut(Out):
    id: int
    seconds: float
    steps: int
    reached: float
    collision: float
    timeout: float
    mean_return: float
    level: int
