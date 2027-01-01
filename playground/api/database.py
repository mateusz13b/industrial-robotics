"""Tables and sessions. The schema is changed only by the migrations in migrations/."""
from datetime import UTC, datetime
from enum import StrEnum

from alembic import command
from alembic.config import Config
from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, TypeDecorator, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .. import ROOT


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self):
        return self in (RunStatus.DONE, RunStatus.FAILED, RunStatus.CANCELLED)


def now():
    return datetime.now(UTC)


class UtcDateTime(TypeDecorator):
    """SQLite forgets the time zone; everything here is UTC."""
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=UTC) if value and value.tzinfo is None else value


class Base(DeclarativeBase):
    pass


class PlanRow(Base):
    __tablename__ = "plans"
    __table_args__ = (Index("ix_plans_robot_scene", "robot", "scene"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now)
    robot: Mapped[str] = mapped_column(String(64))
    scene: Mapped[str] = mapped_column(String(64))
    scene_seed: Mapped[int]
    method: Mapped[str] = mapped_column(String(32))
    seed: Mapped[int]
    start: Mapped[list] = mapped_column(JSON)
    goal: Mapped[list] = mapped_column(JSON)
    outcome: Mapped[str] = mapped_column(String(16))
    planning_seconds: Mapped[float]
    duration: Mapped[float | None]
    goal_error: Mapped[float | None]
    verdict: Mapped[str | None] = mapped_column(String(128))
    metrics: Mapped[dict | None] = mapped_column(JSON)
    boxes: Mapped[list | None] = mapped_column(JSON, deferred=True)  # the scene may change later
    trajectory: Mapped[dict | None] = mapped_column(JSON, deferred=True)
    hand_path: Mapped[list | None] = mapped_column(JSON, deferred=True)


class SceneRow(Base):
    """A scene somebody built in the editor."""
    __tablename__ = "scenes"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    items: Mapped[list] = mapped_column(JSON)


class RunRow(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now)
    started_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    robot: Mapped[str] = mapped_column(String(64))
    scene: Mapped[str] = mapped_column(String(64))
    algorithm: Mapped[str] = mapped_column(String(16))
    minutes: Mapped[float]
    seed: Mapped[int]
    status: Mapped[str] = mapped_column(String(16), default=RunStatus.QUEUED, index=True)
    error: Mapped[str | None]


class ProgressRow(Base):
    """One point of a learning curve."""
    __tablename__ = "progress"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    seconds: Mapped[float]
    steps: Mapped[int]
    reached: Mapped[float]
    collision: Mapped[float]
    timeout: Mapped[float]
    mean_return: Mapped[float]
    level: Mapped[int]


@event.listens_for(Engine, "connect")
def _sqlite(connection, _):
    if type(connection).__module__.startswith("sqlite3"):
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")


def connect(url):
    """Sessions for an up-to-date database."""
    if url.startswith("sqlite:///"):
        from pathlib import Path
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    config = Config(ROOT / "alembic.ini")
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(config, "head")
    return sessionmaker(create_engine(url), expire_on_commit=False)
