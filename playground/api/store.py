"""All database queries in one place."""
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import undefer

from ..errors import Conflict, NotFound
from .database import PlanRow, ProgressRow, RunRow, RunStatus, SceneRow, now

CUSTOM = "custom_"  # names of own scenes: custom_<id>


class Store:
    def __init__(self, sessions):
        self.sessions = sessions

    # Plans

    def add_plan(self, **values):
        with self.sessions.begin() as session:
            row = PlanRow(**values)
            session.add(row)
        return row

    def plan(self, id):
        with self.sessions() as session:
            row = session.get(PlanRow, id, options=[undefer(PlanRow.trajectory), undefer(PlanRow.hand_path), undefer(PlanRow.boxes)])
        return self._found(row, "plan", id)

    def plans(self, limit, offset, robot=None, scene=None):
        query = select(PlanRow).order_by(PlanRow.id.desc()).limit(limit).offset(offset)
        if robot:
            query = query.where(PlanRow.robot == robot)
        if scene:
            query = query.where(PlanRow.scene == scene)
        with self.sessions() as session:
            return session.scalars(query).all()

    def delete_plan(self, id):
        with self.sessions.begin() as session:
            session.delete(self._found(session.get(PlanRow, id), "plan", id))

    # Scenes

    def scenes(self):
        with self.sessions() as session:
            return session.scalars(select(SceneRow).order_by(SceneRow.name)).all()

    def scene_items(self, name):
        """Objects of the scene called custom_<id>, or None."""
        number = name.removeprefix(CUSTOM)
        if number == name or not number.isdecimal() or len(number) > 9:
            return None
        with self.sessions() as session:
            row = session.get(SceneRow, int(number))
        return row and row.items

    def save_scene(self, name, items, id=None):
        try:
            with self.sessions.begin() as session:
                row = self._found(session.get(SceneRow, id), "scene", id) if id else SceneRow()
                row.name, row.items = name, items
                session.add(row)
            return row
        except IntegrityError as error:
            raise Conflict(f"there is already a scene called '{name}'") from error

    def delete_scene(self, id):
        with self.sessions.begin() as session:
            session.delete(self._found(session.get(SceneRow, id), "scene", id))

    # Runs

    def add_run(self, **values):
        with self.sessions.begin() as session:
            row = RunRow(**values, status=RunStatus.QUEUED)
            session.add(row)
        return row

    def run(self, id):
        with self.sessions() as session:
            return self._found(session.get(RunRow, id), "run", id)

    def runs(self, limit, offset):
        with self.sessions() as session:
            return session.scalars(select(RunRow).order_by(RunRow.id.desc()).limit(limit).offset(offset)).all()

    def next_queued(self):
        with self.sessions() as session:
            return session.scalars(
                select(RunRow).where(RunRow.status == RunStatus.QUEUED).order_by(RunRow.id).limit(1)).first()

    def move_run(self, id, source, target, error=None):
        """Change the status only if it still is the expected one. Says whether it did."""
        values = {"status": target, "error": error}
        if target == RunStatus.RUNNING:
            values["started_at"] = now()
        if target.finished:
            values["finished_at"] = now()
        with self.sessions.begin() as session:
            done = session.execute(update(RunRow).where(RunRow.id == id, RunRow.status == source).values(**values))
            return done.rowcount == 1

    def fail_unfinished(self, error):
        """Runs that a stopped server left behind."""
        with self.sessions.begin() as session:
            session.execute(update(RunRow).where(RunRow.status == RunStatus.RUNNING)
                            .values(status=RunStatus.FAILED, error=error, finished_at=now()))

    def add_progress(self, run_id, row):
        with self.sessions.begin() as session:
            session.add(ProgressRow(run_id=run_id, mean_return=row["return"],
                                    **{k: row[k] for k in ("seconds", "steps", "reached", "collision", "timeout", "level")}))

    def progress(self, run_id, after=0):
        with self.sessions() as session:
            return session.scalars(select(ProgressRow).where(ProgressRow.run_id == run_id, ProgressRow.id > after)
                                   .order_by(ProgressRow.id)).all()

    def ping(self):
        with self.sessions() as session:
            session.scalar(select(func.count(RunRow.id)))

    @staticmethod
    def _found(row, kind, id):
        if row is None:
            raise NotFound(f"no {kind} {id}")
        return row
