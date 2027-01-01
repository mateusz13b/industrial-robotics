"""Training jobs: one at a time, each in its own process, so a crash or a full GPU never takes the server down."""
import json
import logging
import subprocess
import sys
import threading

from .. import ROOT, policy
from ..errors import Conflict
from ..service import RANDOM_SCENE
from .database import RunStatus

log = logging.getLogger(__name__)


STOPPED = "the server stopped during this run"


def training_command(run, file, device=None):
    command = [sys.executable, "-W", "ignore", "-m", "playground.train", "--robot", run.robot, "--algorithm", run.algorithm,
               "--minutes", str(run.minutes), "--seed", str(run.seed), "--file", str(file), "--no-evaluation"]
    if device:
        command += ["--device", device]
    if run.scene != RANDOM_SCENE:
        command += ["--scene", run.scene]
    return command


class TrainingQueue:
    """A thread takes queued runs from the database and copies the progress of the process into it.

    Checkpoints stay in the folder of the run. Only a run that ends well replaces the policy in use.
    """

    def __init__(self, store, folder, device=None, command=training_command, publish=policy.publish):
        self.store, self.folder, self.device = store, folder, device
        self.command, self.publish = command, publish
        self._wake, self._stop = threading.Event(), threading.Event()
        self._lock = threading.Lock()  # guards the two fields below
        self._process, self._run_id = None, None
        self._thread = threading.Thread(target=self._work, name="training-queue", daemon=True)

    def start(self):
        self.store.fail_unfinished(STOPPED)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self._terminate()
        self._thread.join(timeout=15)

    def submit(self, **values):
        run = self.store.add_run(**values)
        self._wake.set()
        return run

    def checkpoint(self, id):
        return self.folder / str(id) / "policy.pt"

    def cancel(self, id):
        run = self.store.run(id)
        if not self.store.move_run(id, RunStatus.QUEUED, RunStatus.CANCELLED) \
                and not self.store.move_run(id, RunStatus.RUNNING, RunStatus.CANCELLED):
            raise Conflict(f"run {id} is already {self.store.run(id).status}")
        self._terminate(only=run.id)
        return self.store.run(id)

    def _terminate(self, only=None):
        with self._lock:
            if self._process and (only is None or only == self._run_id):
                self._process.terminate()

    def _work(self):
        while not self._stop.is_set():
            try:
                run = self.store.next_queued()
                if run is None:
                    self._wake.wait(timeout=5)
                    self._wake.clear()
                elif self.store.move_run(run.id, RunStatus.QUEUED, RunStatus.RUNNING):
                    self._execute(run)
            except Exception:
                log.exception("training queue")
                self._stop.wait(1)

    def _execute(self, run):
        log.info("run %s starts: %s %s", run.id, run.robot, run.algorithm)
        file, error = self.checkpoint(run.id), STOPPED
        try:
            with self._lock:
                if self._stop.is_set():
                    return
                # Errors go to the same pipe: two pipes read one after the other could block the process.
                self._process = subprocess.Popen(self.command(run, file, self.device), cwd=ROOT, encoding="utf-8",
                                                 errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self._run_id = run.id
            if self.store.run(run.id).status != RunStatus.RUNNING:  # cancelled before the process existed
                self._process.terminate()
            tail = []
            for line in self._process.stdout:
                row = _parse(line)
                if row:
                    self.store.add_progress(run.id, row)
                else:
                    tail = [*tail, line.rstrip()][-20:]
            code = self._process.wait()
            if code == 0:
                error = None
                if self.store.run(run.id).status == RunStatus.RUNNING:
                    self.publish(file, policy.path(run.algorithm, run.robot))
            elif not self._stop.is_set():
                error = "\n".join(tail) or f"exit code {code}"
        except Exception as problem:
            log.exception("run %s", run.id)
            error = repr(problem)
            self._terminate()
        finally:
            with self._lock:
                self._process = self._run_id = None
            # Does nothing when the run was cancelled in the meantime.
            self.store.move_run(run.id, RunStatus.RUNNING, RunStatus.FAILED if error else RunStatus.DONE, error)
            log.info("run %s ends: %s", run.id, self.store.run(run.id).status)


def _parse(line):
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) and "steps" in row and "return" in row else None
