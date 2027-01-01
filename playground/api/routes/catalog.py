"""What can be chosen: robots, scenes, methods."""
from fastapi import APIRouter

from ..dependencies import Service
from ..schemas import Box, MethodOut, Name, RobotDetails, RobotOut, Seed, TaskIn, TaskOut

router = APIRouter(tags=["catalog"])


@router.get("/robots")
def robots(service: Service) -> list[RobotOut]:
    return service.robots()


@router.get("/robots/{name}")
def robot(name: Name, service: Service) -> RobotDetails:
    return service.describe(name)


@router.get("/robots/{name}/methods")
def methods(name: Name, service: Service) -> list[MethodOut]:
    return service.methods(name)


@router.get("/scenes")
def scenes(service: Service) -> list[str]:
    return service.scenes()


@router.get("/robots/{name}/scenes/{scene}")
def boxes(name: Name, scene: Name, service: Service, seed: Seed = 0) -> list[Box]:
    """The boxes of a scene in metres: scenes scale with the reach of the robot."""
    return service.boxes(name, scene, seed)


@router.post("/tasks")
def random_task(task: TaskIn, service: Service) -> TaskOut:
    """A random start pose and a goal that the robot can reach."""
    return service.random_task(**task.model_dump())
