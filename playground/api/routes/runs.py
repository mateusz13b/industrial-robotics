"""Training runs and their learning curves."""
import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status
from fastapi.concurrency import run_in_threadpool

from ...errors import NotFound
from ..database import RunStatus
from ..dependencies import Config, Database, Limit, Offset, Queue, Service
from ..schemas import ProgressOut, RunIn, RunOut

router = APIRouter(prefix="/runs", tags=["training"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
def create(request: RunIn, service: Service, queue: Queue) -> RunOut:
    """Queue a training. The policy replaces the earlier one of the same robot and algorithm."""
    service.methods(request.robot)
    if request.scene not in service.scenes():
        raise NotFound(f"no scene '{request.scene}'")
    return queue.submit(**request.model_dump())


@router.get("")
def many(store: Database, limit: Limit = 20, offset: Offset = 0) -> list[RunOut]:
    return store.runs(limit, offset)


@router.get("/{id}")
def one(id: int, store: Database) -> RunOut:
    return store.run(id)


@router.get("/{id}/progress")
def progress(id: int, store: Database) -> list[ProgressOut]:
    store.run(id)
    return store.progress(id)


@router.post("/{id}/cancel")
def cancel(id: int, queue: Queue) -> RunOut:
    return queue.cancel(id)


@router.websocket("/{id}/live")
async def live(socket: WebSocket, id: int, store: Database, settings: Config):
    """Sends {"run": ...} when the status changes and {"progress": [...]} for new points; closes at the end."""
    origin = socket.headers.get("origin")
    if origin and origin.split("://")[-1] != socket.headers.get("host"):
        # Browsers let any page open a WebSocket, so other sites are refused here.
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
