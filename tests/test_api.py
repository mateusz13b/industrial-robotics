"""The web API from the outside: real database, real planning, and a stand-in for the training process."""
import json
import sys
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from playground import robot
from playground.api.app import create_app
from playground.api.database import RunStatus, connect
from playground.api.jobs import TrainingQueue
from playground.api.settings import Settings
from playground.api.store import Store

NAME = robot.names()[0]
POINT = {"seconds": 1, "steps": 10, "reached": .5, "collision": .25, "timeout": .25, "return": 1.5, "level": 0}


def script(run, device):
    """Instead of a training: seed 0 works, 1 crashes, 2 runs until it is stopped."""
    body = {0: "", 1: "raise SystemExit('out of memory')", 2: "time.sleep(60)"}[run.seed]
    return [sys.executable, "-c", f"import time\nprint('loading')\nprint({json.dumps(json.dumps(POINT))}, flush=True)\n{body}"]


@pytest.fixture
def client(tmp_path):
    settings = Settings(data=tmp_path, allowed_hosts=["testserver"], poll_seconds=0.02)
    app = create_app(settings, queue=lambda store, device: TrainingQueue(store, device, script))
    with TestClient(app) as client:
        yield client


def start(client, seed):
    response = client.post("/api/runs", json={"robot": NAME, "algorithm": "ppo", "seed": seed})
    assert response.status_code == 202
    return response.json()["id"]


def wait(client, id, *wanted):
    for _ in range(200):
        run = client.get(f"/api/runs/{id}").json()
        if run["status"] in wanted:
            return run
        time.sleep(0.05)
    raise AssertionError(f"still {run['status']}")


def test_catalog(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert NAME in [r["name"] for r in client.get("/api/robots").json()]
    about = client.get(f"/api/robots/{NAME}").json()
    assert len(about["joints"]) == len(about["max_speed"])
    assert "random" in client.get("/api/scenes").json()
    assert len(client.get(f"/api/robots/{NAME}/scenes/passage").json()) == 2
    first, again = (client.get(f"/api/robots/{NAME}/scenes/random?seed=5").json() for _ in range(2))
    assert first == again


@pytest.mark.parametrize("path", ["/api/robots/nobody", "/api/robots/nobody/methods", f"/api/robots/{NAME}/scenes/moon",
                                  "/api/plans/99", "/api/runs/99", "/api/runs/99/progress"])
def test_unknown_things_are_404(client, path):
    response = client.get(path)
    assert response.status_code == 404 and response.json()["detail"]


def test_plan_is_stored_and_deleted(client, tmp_path, monkeypatch):
    import numpy as np

    from playground import planners, trajectory
    stay = lambda arm, task, seed: trajectory.Trajectory.from_speeds(
        task["start"].cpu().numpy().repeat(3, 0), np.zeros((3, arm.n)), 0.1)
    monkeypatch.setitem(planners.PLANNERS, "stay", stay)
    task = client.post("/api/tasks", json={"robot": NAME, "scene": "wall"}).json()
    request = {"robot": NAME, "scene": "wall", "method": "stay", **task}
    plan = client.post("/api/plans", json=request)
    assert plan.status_code == 201
    plan = plan.json()
    assert plan["duration"] == pytest.approx(0.2) and len(plan["hand_path"]) == 3
    assert client.get(f"/api/plans/{plan['id']}").json() == plan
    assert "trajectory" not in client.get(f"/api/plans?robot={NAME}").json()[0]
    assert client.get("/api/plans?robot=other").json() == []
    assert client.delete(f"/api/plans/{plan['id']}").status_code == 204
    assert client.get(f"/api/plans/{plan['id']}").status_code == 404


def test_bad_plans(client):
    task = client.post("/api/tasks", json={"robot": NAME, "scene": "free"}).json()
    good = {"robot": NAME, "scene": "free", "method": "none", **task}
    assert client.post("/api/plans", json=good).status_code == 404          # no such method
    for change in ({"goal": [1, 2]}, {"start": []}, {"scene": "../x"}, {"scene_seed": -1}):
        assert client.post("/api/plans", json=good | change).status_code == 422
    text = json.dumps(good).replace(str(task["goal"][0]), "NaN", 1)
    assert client.post("/api/plans", content=text, headers={"content-type": "application/json"}).status_code == 422


def test_run_and_its_live_curve(client):
    id = start(client, 0)
    messages = []
    with client.websocket_connect(f"/api/runs/{id}/live") as socket:
        with pytest.raises(WebSocketDisconnect):
            while True:
                messages.append(socket.receive_json())
    assert messages[-1]["run"]["status"] == "done"
    assert sum(len(m.get("progress", [])) for m in messages) == 1
    assert client.get(f"/api/runs/{id}/progress").json()[0]["mean_return"] == 1.5


def test_crashed_run_keeps_its_message(client):
    run = wait(client, start(client, 1), "failed")
    assert "out of memory" in run["error"] and run["finished_at"]


def test_cancel_running_and_queued(client):
    running, queued = start(client, 2), start(client, 2)
    wait(client, running, "running")
    assert client.get(f"/api/runs/{queued}").json()["status"] == "queued"
    assert client.post(f"/api/runs/{queued}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/runs/{running}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/runs/{running}/cancel").status_code == 409
    wait(client, start(client, 0), "done")                                  # the queue goes on
    assert client.get(f"/api/runs/{running}").json()["status"] == "cancelled"


def test_runs_are_checked(client):
    good = {"robot": NAME, "algorithm": "ppo"}
    assert client.post("/api/runs", json=good | {"algorithm": "magic"}).status_code == 422
    assert client.post("/api/runs", json=good | {"minutes": 0}).status_code == 422
    assert client.post("/api/runs", json=good | {"robot": "nobody"}).status_code == 404
    assert client.post("/api/runs", json=good | {"scene": "moon"}).status_code == 404


def test_other_websites_are_refused(client):
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/api/runs/{start(client, 0)}/live", headers={"origin": "http://evil.example"}) as socket:
            socket.receive_json()


def test_server_that_stopped_leaves_no_running_runs(tmp_path):
    store = Store(connect(f"sqlite:///{tmp_path / 'x.db'}"))
    run = store.add_run(robot=NAME, scene="random", algorithm="ppo", minutes=1, seed=0)
    store.move_run(run.id, RunStatus.QUEUED, RunStatus.RUNNING)
    store.fail_unfinished("stopped")
    assert store.run(run.id).status == "failed"


def test_migrations_match_the_tables(tmp_path):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from playground.api.database import Base
    sessions = connect(f"sqlite:///{tmp_path / 'x.db'}")
    with sessions.kw["bind"].connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
