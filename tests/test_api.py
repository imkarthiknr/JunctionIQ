from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from junctioniq.api import create_app

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(home=ROOT, workers=1)) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["dqn_model"] is True


def test_scenario_and_policies(client):
    geo = client.get("/api/scenario").json()
    assert len(geo["junctions"]) == 4
    ids = [p["id"] for p in client.get("/api/policies").json()]
    assert {"fixed", "max-pressure", "dqn"} <= set(ids)


def test_published_results(client):
    rows = client.get("/api/results").json()
    assert any("DQN" in r["label"] for r in rows)


def test_simulate_and_cache(client):
    params = {"policy": "fixed:20", "seed": 2, "scale": 0.3}
    first = client.get("/api/simulate", params=params)
    assert first.status_code == 200 and first.json()["arrived"] > 0
    assert client.get("/api/simulate", params=params).json() == first.json()


def test_replay(client):
    r = client.get("/api/replay", params={"policy": "dqn", "seed": 2, "scale": 0.3, "every": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Double DQN (ours)" and body["frames"][0]["t"] == 5


@pytest.mark.parametrize(
    "params", [{"policy": "nope"}, {"policy": "dqn", "scale": 5}, {"policy": "dqn", "seed": -1}]
)
def test_bad_requests(client, params):
    assert client.get("/api/replay", params=params).status_code == 422


def test_serves_the_dashboard_when_built(tmp_path):
    (tmp_path / "index.html").write_text("<h1>JunctionIQ</h1>")
    with TestClient(create_app(home=ROOT, workers=1, static_dir=tmp_path)) as c:
        assert "JunctionIQ" in c.get("/").text
