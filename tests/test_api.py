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


def script(run, file, device):
    """Instead of a training: seed 0 works, 1 crashes, 2 runs until it is stopped."""
    body = {0: "", 1: "raise SystemExit('out of memory')", 2: "time.sleep(60)"}[run.seed]
    return [sys.executable, "-c", f"import time\nprint('loading')\nprint({json.dumps(json.dumps(POINT))}, flush=True)\n{body}"]


class Published(list):
    """Records which policies would have been replaced."""

    def append_pair(self, file, target):
        self.append((file, target))


@pytest.fixture
def client(tmp_path):
    published = Published()
    settings = Settings(data=tmp_path, allowed_hosts=["testserver"], poll_seconds=0.02)
    app = create_app(settings, queue=lambda *args: TrainingQueue(*args, command=script, publish=published.append_pair))
    app.state.published = published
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
    assert plan["verdict"] == "ok" and plan["metrics"]["hand_distance"] == pytest.approx(0, abs=1e-5)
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


def test_own_scene_from_the_catalogue_to_a_plan(client):
    assert client.get("/api/objects").json()["problems"] == {}
    items = [{"object": "shelf", "position": [0.6, 0, 0.1]}, {"object": "crate", "position": [0.6, 0, 0.6], "turn": [0, 0, 1, 1]}]
    fallen = client.post("/api/scenes/drop", json={"items": items}).json()["items"]
    assert fallen[0]["position"][2] == pytest.approx(0, abs=0.01) and fallen[1]["position"][2] == pytest.approx(0.46, abs=0.01)
    made = client.post("/api/scenes/custom", json={"name": " My shelf ", "items": fallen})
    assert made.status_code == 201 and made.json()["name"] == "My shelf"
    id = made.json()["id"]
    assert client.post("/api/scenes/custom", json={"name": "My shelf", "items": []}).status_code == 409
    assert [s["id"] for s in client.get("/api/scenes/custom").json()] == [id]

    scene = f"custom_{id}"
    assert len(client.get(f"/api/robots/{NAME}/scenes/{scene}").json()) == 6
    task = client.post("/api/tasks", json={"robot": NAME, "scene": scene}).json()
    plan = client.post("/api/plans", json={"robot": NAME, "scene": scene, "method": "rrt_connect", **task}).json()
    assert client.put(f"/api/scenes/custom/{id}", json={"name": "Empty", "items": []}).status_code == 200
    assert client.get(f"/api/robots/{NAME}/scenes/{scene}").json() == []
    assert len(client.get(f"/api/plans/{plan['id']}").json()["boxes"]) == 6             # a plan keeps its scene
    assert client.post("/api/runs", json={"robot": NAME, "algorithm": "ppo", "scene": scene}).status_code == 404
    assert client.delete(f"/api/scenes/custom/{id}").status_code == 204
    assert client.get(f"/api/robots/{NAME}/scenes/{scene}").status_code == 404
    assert client.put(f"/api/scenes/custom/{id}", json={"name": "x", "items": []}).status_code == 404


def test_bad_layouts(client):
    good = {"object": "shelf", "position": [0, 0, 0]}
    send = lambda *items: client.post("/api/scenes/drop", json={"items": list(items)}).status_code
    assert send() == 200
    assert send(good | {"object": "unicorn"}) == 404
    assert send(good, good) == 422                                          # inside each other
    for change in ({"position": [0, 0]}, {"position": [0, 0, 1e9]}, {"turn": [0, 0, 0, 0]}, {"object": "../x"}):
        assert send(good | change) == 422
    assert send(*[good] * 41) == 422
    barrels = [{"object": "barrel", "position": [i % 8, i // 8, 0]} for i in range(40)]
    assert client.post("/api/scenes/custom", json={"name": "many", "items": barrels}).status_code == 422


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
    [(file, target)] = client.app.state.published
    assert file.parent.name == str(id) and target.name == f"{NAME}-ppo.pt"


def test_crashed_run_keeps_its_message(client):
    run = wait(client, start(client, 1), "failed")
    assert "out of memory" in run["error"] and run["finished_at"]
    assert client.app.state.published == []                                 # the earlier policy stays


def test_cancel_running_and_queued(client):
    running, queued = start(client, 2), start(client, 2)
    wait(client, running, "running")
    assert client.get(f"/api/runs/{queued}").json()["status"] == "queued"
    assert client.post(f"/api/runs/{queued}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/runs/{running}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/runs/{running}/cancel").status_code == 409
    assert client.app.state.published == []                                 # the earlier policy stays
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


def test_other_websites_cannot_cancel(client):
    id = start(client, 2)
    assert client.post(f"/api/runs/{id}/cancel", headers={"origin": "http://evil.example"}).status_code == 403
    assert client.post(f"/api/runs/{id}/cancel", headers={"origin": "http://testserver"}).status_code == 200


def test_live_of_an_unknown_run_and_huge_numbers(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/runs/99/live") as socket:
            socket.receive_json()
    assert client.get("/api/runs/99999999999999999999").status_code == 422
    assert client.get("/api/plans?offset=99999999999999999999").status_code == 422


def test_page_may_leave_during_a_run(client):
    id = start(client, 2)
    with client.websocket_connect(f"/api/runs/{id}/live") as socket:
        socket.receive_json()
    assert client.get("/api/health").status_code == 200
    client.post(f"/api/runs/{id}/cancel")


def test_shutdown_stops_the_training_and_second_server_is_refused(tmp_path):
    settings = Settings(data=tmp_path, allowed_hosts=["testserver"])
    make = lambda: create_app(settings, queue=lambda *args: TrainingQueue(*args, command=script))
    with TestClient(make()) as client:
        id = start(client, 2)
        wait(client, id, "running")
        with pytest.raises(RuntimeError, match="another server"):
            with TestClient(make()):
                pass
        assert client.get(f"/api/runs/{id}").json()["status"] == "running"
    with TestClient(make()) as client:
        run = client.get(f"/api/runs/{id}").json()
        assert run["status"] == "failed" and "server stopped" in run["error"]


def test_learned_policy_over_the_api(client, tmp_path, monkeypatch):
    from playground import policy, train
    monkeypatch.setattr(policy, "ROOT", tmp_path)
    file = train.train(NAME, "ppo", 0.01, lambda row: None, device="cpu", arms=8, file=tmp_path / "run" / "policy.pt")
    policy.publish(file, policy.path("ppo", NAME))
    (tmp_path / "policies" / "stray.pt").write_text("")
    assert {"name": "ppo", "kind": "policy"} in client.get(f"/api/robots/{NAME}/methods").json()
    task = client.post("/api/tasks", json={"robot": NAME, "scene": "free"}).json()
    request = {"robot": NAME, "scene": "free", "method": "ppo", **task}
    assert client.post("/api/plans", json=request).json()["outcome"] in ("reached", "collision", "timeout")
    assert client.post("/api/plans", json=request | {"goal": [1e300, 0, 0]}).status_code == 422
    run = start(client, 0)
    assert client.post(f"/api/runs/{run}/preview", json={}).status_code == 404
    policy.publish(file, client.app.state.queue.checkpoint(run))
    shown = client.post(f"/api/runs/{run}/preview", json={"scene": "wall"}).json()
    assert len(shown["boxes"]) == 1 and len(shown["hand_path"]) == len(shown["trajectory"]["t"])
    policy.path("ppo", NAME).write_bytes(b"broken")
    response = client.post("/api/plans", json=request)
    assert response.status_code == 422 and "train it again" in response.json()["detail"]


def test_changing_the_runs_table_keeps_the_curves(tmp_path):
    """What a later migration does to SQLite must not delete the progress of the runs."""
    import sqlalchemy as sa
    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    store = Store(connect(f"sqlite:///{tmp_path / 'x.db'}"))
    run = store.add_run(robot=NAME, scene="random", algorithm="ppo", minutes=1, seed=0)
    store.add_progress(run.id, POINT)
    with store.sessions.kw["bind"].connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")               # as in migrations/env.py
        connection.commit()
        with connection.begin():
            with Operations(MigrationContext.configure(connection)).batch_alter_table("runs", recreate="always") as batch:
                batch.add_column(sa.Column("note", sa.String))
    assert len(store.progress(run.id)) == 1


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
