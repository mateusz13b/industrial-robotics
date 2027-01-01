"""Shared objects of the running app, handed to the routes by FastAPI."""
from typing import Annotated

from fastapi import Depends, Path, Query
from starlette.requests import HTTPConnection

from ..service import Playground
from .jobs import TrainingQueue
from .settings import Settings
from .store import Store


def foreign(connection: HTTPConnection):
    """Whether a page of another website sent this. Browsers always name the origin of such requests."""
    origin = connection.headers.get("origin")
    return origin is not None and origin.split("://")[-1] != connection.headers.get("host")


def _service(connection: HTTPConnection): return connection.app.state.service
def _store(connection: HTTPConnection): return connection.app.state.store
def _queue(connection: HTTPConnection): return connection.app.state.queue
def _settings(connection: HTTPConnection): return connection.app.state.settings


Service = Annotated[Playground, Depends(_service)]
Database = Annotated[Store, Depends(_store)]
Queue = Annotated[TrainingQueue, Depends(_queue)]
Config = Annotated[Settings, Depends(_settings)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, lt=2 ** 31)]
Id = Annotated[int, Path(ge=1, lt=2 ** 31)]
