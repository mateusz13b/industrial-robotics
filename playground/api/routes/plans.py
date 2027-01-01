"""Plan a motion and read old ones."""
from fastapi import APIRouter, status

from ..dependencies import Database, Id, Limit, Offset, Service
from ..schemas import Name, PlanIn, PlanOut, PlanSummary

router = APIRouter(prefix="/plans", tags=["plans"])


@router.post("", status_code=status.HTTP_201_CREATED)
def create(request: PlanIn, service: Service, store: Database) -> PlanOut:
    """A plan that fails is stored too: its outcome says why."""
    plan = service.plan(**request.model_dump())
    return store.add_plan(
        **request.model_dump(), outcome=plan.outcome, planning_seconds=plan.planning_seconds, goal_error=plan.goal_error,
        duration=plan.trajectory and plan.trajectory.duration, trajectory=plan.trajectory and plan.trajectory.to_dict(),
        hand_path=plan.hand_path, boxes=plan.boxes, verdict=plan.verdict, metrics=plan.metrics)


@router.get("")
def many(store: Database, limit: Limit = 20, offset: Offset = 0, robot: Name | None = None,
         scene: Name | None = None) -> list[PlanSummary]:
    """Newest first, without the trajectories."""
    return store.plans(limit, offset, robot, scene)


@router.get("/{id}")
def one(id: Id, store: Database) -> PlanOut:
    return store.plan(id)


@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
def delete(id: Id, store: Database) -> None:
    store.delete_plan(id)
