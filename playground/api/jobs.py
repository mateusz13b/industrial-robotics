"""Training jobs: one at a time, each in its own process, so a crash or a full GPU never takes the server down."""
import json
import logging
import subprocess
import sys
import threading

from .. import ROOT
from ..errors import Conflict
from .database import RunStatus

log = logging.getLogger(__name__)


def training_command(run, device):
    command = [sys.executable, "-W", "ignore", "-m", "playground.train", "--robot", run.robot, "--algorithm", run.algorithm,
               "--minutes", str(run.minutes), "--seed", str(run.seed), "--device", device, "--no-evaluation"]
    return command if run.scene == "random" else [*command, "--scene", run.scene]


class TrainingQueue:
    """A thread takes queued runs from the database and copies the progress of the process into it."""

    def __init__(self, store, device, command=training_command, logs=None):
        self.store, self.device, self.command, self.logs = store, device, command, logs
        self._wake, self._stop = threading.Event(), threading.Event()
        self._lock = threading.Lock()  # guards the two fields below
        self._process, self._run_id = None, None
        self._thread = threading.Thread(target=self._work, name="training-queue", daemon=True)

    def start(self):
        self.store.fail_unfinished("the server stopped during this run")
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
        error = "the server stopped during this run"
        try:
            with self._lock:
                if self._stop.is_set():
                    return
                # Errors go to the same pipe: two pipes read one after the other could block the process.
                self._process = subprocess.Popen(self.command(run, self.device), cwd=ROOT, text=True,
                                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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
            error = None if code == 0 else "\n".join(tail) or f"exit code {code}"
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
