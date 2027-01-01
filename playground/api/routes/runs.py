"""Training runs and their learning curves."""
import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status
from fastapi.concurrency import run_in_threadpool

from ...errors import NotFound
from ..database import RunStatus
from ..dependencies import Config, Database, Id, Limit, Offset, Queue, Service, foreign
from ..schemas import PreviewIn, PreviewOut, ProgressOut, RunIn, RunOut

router = APIRouter(prefix="/runs", tags=["training"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
def create(request: RunIn, service: Service, queue: Queue) -> RunOut:
    """Queue a training. If it ends well, its policy replaces the earlier one of the same robot and algorithm."""
    service.check(request.robot, request.scene)
    return queue.submit(**request.model_dump())


@router.get("")
def many(store: Database, limit: Limit = 20, offset: Offset = 0) -> list[RunOut]:
    return store.runs(limit, offset)


@router.get("/{id}")
def one(id: Id, store: Database) -> RunOut:
    return store.run(id)


@router.get("/{id}/progress")
def progress(id: Id, store: Database) -> list[ProgressOut]:
    store.run(id)
    return store.progress(id)


@router.post("/{id}/preview")
def preview(id: Id, request: PreviewIn, service: Service, store: Database, queue: Queue) -> PreviewOut:
    """What the newest checkpoint of a run does with one task. Nothing is stored."""
    run, file = store.run(id), queue.checkpoint(id)
    if not file.exists():
        raise NotFound(f"run {id} has no checkpoint yet")
    place = {"scene": request.scene, "scene_seed": request.scene_seed}
    task = service.random_task(run.robot, **place, seed=request.seed)
    plan = service.plan(run.robot, method=run.algorithm, **place, **task, checkpoint=file)
    return {"boxes": service.boxes(run.robot, **place), "goal": task["goal"], "outcome": plan.outcome,
            "trajectory": plan.trajectory.to_dict(), "hand_path": plan.hand_path}


@router.post("/{id}/cancel")
def cancel(id: Id, queue: Queue) -> RunOut:
    return queue.cancel(id)


@router.websocket("/{id}/live")
async def live(socket: WebSocket, id: Id, store: Database, settings: Config):
    """Sends {"run": ...} when the status changes and {"progress": [...]} for new points; closes at the end."""
    if foreign(socket):
        return await socket.close(status.WS_1008_POLICY_VIOLATION)
    await socket.accept()
    # Reading notices a closed page even while there is nothing to send.
    gone = asyncio.create_task(_until_closed(socket))
    last, known = 0, None
    try:
        while not gone.done():
            # The status is read before the points, so the last points are never missed.
            run = await run_in_threadpool(store.run, id)
            rows = await run_in_threadpool(store.progress, id, last)
            if rows:
                last = rows[-1].id
                await socket.send_json({"progress": [ProgressOut.model_validate(r).model_dump() for r in rows]})
            if run.status != known:
                known = run.status
                await socket.send_json({"run": RunOut.model_validate(run).model_dump(mode="json")})
            if RunStatus(run.status).finished:
                return await socket.close()
            await asyncio.wait([gone], timeout=settings.poll_seconds)
    except NotFound as error:
        await socket.close(status.WS_1008_POLICY_VIOLATION, str(error))
    except WebSocketDisconnect:
        pass
    finally:
        gone.cancel()


async def _until_closed(socket):
    while (await socket.receive())["type"] != "websocket.disconnect":
        pass
