import json
from pathlib import Path

import pytest

from junctioniq.replay import (
    VEHICLE_KINDS,
    export_demo,
    geometry,
    published_results,
    record_day,
    replay_name,
)

MODEL = Path(__file__).parents[1] / "models" / "dqn-kowdenahalli.pt"


def test_geometry_has_the_four_signals():
    geo = geometry()
    names = {j["name"] for j in geo["junctions"]}
    assert names == {"North-west", "North-east", "South-west", "South-east"}
    x0, y0, x1, y1 = geo["view"]
    for j in geo["junctions"]:
        assert x0 < j["center"][0] < x1 and y0 < j["center"][1] < y1
        links = sorted(i for head in j["heads"] for i in head["links"])
        assert links == list(range(len(j["phases"][0])))  # every signal index has a head
    assert all(len(lane["shape"]) >= 2 for lane in geo["lanes"])


def test_record_day_frames():
    replay = record_day("max-pressure", seed=4, scale=0.3, every=2, drain=600)
    frames = replay["frames"]
    assert replay["label"] == "Max-pressure" and replay["metrics"]["arrived"] > 0
    assert [f["t"] for f in frames[:3]] == [2, 4, 6]
    busy = max(frames, key=lambda f: len(f["v"]))
    assert len(busy["v"]) % 5 == 0 and len(busy["v"]) > 0
    _, x, y, angle, code = busy["v"][:5]
    x0, y0, x1, y1 = geometry()["view"]
    assert x0 - 30 <= x / 10 <= x1 + 30 and y0 - 30 <= y / 10 <= y1 + 30  # decimetres
    assert 0 <= angle < 360 and code // 2 < len(VEHICLE_KINDS)
    assert len(busy["s"]) == len(busy["q"]) == 4
    assert frames[-1]["a"] == replay["metrics"]["arrived"]
    json.dumps(replay)  # plain JSON


def test_published_results(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(
        "policy,seed,demand_scale,mean_travel_time_s,mean_stopped_time_s,mean_junction_queue,"
        "max_junction_queue,teleported,still_in_network\n"
        "A,1,1,10,1,1,1,0,0\nA,2,1,20,1,1,1,0,0\nB,1,1,5,1,1,1,0,0\n"
    )
    rows = published_results(path)
    assert [r["label"] for r in rows] == ["A", "B"]
    assert rows[0]["mean_travel_time_s"] == {"mean": 15.0, "std": 5.0}


def test_replay_name():
    assert replay_name("fixed:20", 1000, 1.0) == "fixed-20-1000-x1"


@pytest.mark.slow
@pytest.mark.skipif(not MODEL.is_file(), reason="needs the published model")
def test_export_demo(tmp_path):
    manifest = export_demo(
        tmp_path,
        MODEL,
        seeds=[5],
        scale=0.3,
        policies=["fixed:20", "dqn"],
        workers=1,
        log=lambda *_: None,
    )
    data = json.loads(manifest.read_text())
    assert [r["policy"] for r in data["replays"]] == ["fixed:20", "dqn"]
    for entry in data["replays"]:
        assert (tmp_path / entry["file"]).is_file()
    assert (tmp_path / "geometry.json").is_file()
