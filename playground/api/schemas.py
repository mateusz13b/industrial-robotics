"""What goes in and out over HTTP."""
import math
from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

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


Metres = Annotated[float, AfterValidator(_finite), Field(ge=-20, le=20)]


def _unit(value):
    length = math.sqrt(sum(v * v for v in value))
    if length < 1e-6:
        raise ValueError("must not be zero")
    return [v / length for v in value]


class Item(Out):
    """An object of the catalogue at its place."""
    object: Name
    position: Annotated[list[Metres], Field(min_length=3, max_length=3)]
    turn: Annotated[list[Number], Field(min_length=4, max_length=4), AfterValidator(_unit)] = [0, 0, 0, 1]   # quaternion x, y, z, w


Items = Annotated[list[Item], Field(max_length=40)]


class Layout(BaseModel):
    items: Items


class SceneIn(Layout):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class SceneOut(Out):
    id: int
    created_at: datetime
    name: str
    items: list[Item]


class PartBox(BaseModel):
    centre: list[float]
    size: list[float]


class ThingOut(BaseModel):
    id: str
    name: str
    color: str
    mass: float
    boxes: list[PartBox]
    mesh: str | None
    scale: float
    shift: list[float]


class Catalogue(BaseModel):
    objects: list[ThingOut]
    problems: dict[str, str]   # file name and what is wrong with it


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
    boxes: list[Box] | None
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
