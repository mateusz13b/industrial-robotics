"""The application: python -m playground.api"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import ROOT
from ..errors import Conflict, Invalid, NotFound, PlaygroundError
from ..service import Playground
from .database import connect
from .dependencies import Database, foreign
from .jobs import TrainingQueue
from .routes import catalog, editor, plans, runs
from .settings import Settings
from .store import Store

log = logging.getLogger(__name__)
STATUS = {NotFound: 404, Conflict: 409, Invalid: 422}


def create_app(settings=None, queue=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        settings.data.mkdir(parents=True, exist_ok=True)
        # A second server on the same data would take over the queue of the first one.
        lock = FileLock(settings.data / "server.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout:
            raise RuntimeError(f"another server already uses {settings.data}") from None
        with lock:
            app.state.settings = settings
            app.state.store = Store(connect(settings.database))
            app.state.service = Playground(settings.device, find_scene=app.state.store.scene_items)
            app.state.queue = (queue or TrainingQueue)(app.state.store, settings.data, settings.training_device)
            app.state.queue.start()
            try:
                yield
            finally:
                app.state.queue.stop()

    app = FastAPI(title="RL Playground", version="0.1.0", lifespan=lifespan)
    # The server has no login and listens on this computer only. Checking the host name keeps other web
    # pages from reaching it through a domain of their own that points to 127.0.0.1.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)

    @app.exception_handler(PlaygroundError)
    async def expected(_: Request, error: PlaygroundError):
        return JSONResponse({"detail": str(error)}, STATUS.get(type(error), 400))

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError):
        # Without the input itself: it may hold NaN, which JSON cannot carry back.
        return JSONResponse({"detail": [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]}, 422)

    @app.middleware("http")
    async def guard_and_log(request: Request, call_next):
        begin = time.perf_counter()
        if request.method not in ("GET", "HEAD") and foreign(request):
            return JSONResponse({"detail": "requests from other websites are refused"}, 403)
        response = await call_next(request)
        if request.url.path.startswith("/api"):
            log.info("%s %s %s %.0f ms", request.method, request.url.path, response.status_code,
                     (time.perf_counter() - begin) * 1000)
        return response

    api = APIRouter(prefix="/api")
    for part in (catalog, editor, plans, runs):
        api.include_router(part.router)

    @api.get("/health", tags=["health"])
    def health(store: Database) -> dict[str, str]:
        store.ping()
        return {"status": "ok"}

    app.include_router(api)
    app.mount("/objects", StaticFiles(directory=ROOT / "objects"))
    app.mount("/robots", StaticFiles(directory=ROOT / "robots"))
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app
