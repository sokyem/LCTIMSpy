"""diaPASEF through the API: the MS2-extracted demo study, MS2 fragment
chromatograms and results, and adding fragment transitions."""

import pytest
from fastapi.testclient import TestClient

from LCTIMSpy.server.app import create_app
from LCTIMSpy.server.settings import ServerSettings
from tests.e2e.demo_server import build_dia_study

TOKEN = "t"
AUTH = {"X-LCTIMS-Token": TOKEN}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("ms2_api")
    settings = ServerSettings(cache_dir=root / "cache", state_dir=root / "server",
                              scratch_dir=root / "scratch", token=TOKEN)
    app = create_app(settings)
    state = app.state.lctims
    path = build_dia_study(root, state.cache, state.registry)
    with TestClient(app, headers=AUTH) as c:
        assert c.post("/api/project/open", json={"path": str(path)}).status_code == 200
        yield c


def _rev(c):
    return c.get("/api/project/status").json()["rev"]


def _precursor(c, group=1, molecule=0, index=0):
    return c.get("/api/project").json()["project"]["groups"][group]["molecules"][molecule]["precursors"][index]


def test_dia_runs_are_found_with_their_ms2_extraction(env):
    c = env
    ds = c.get("/api/datasets").json()
    dia = [d for d in ds if d["name"].startswith("DIA_")]
    assert len(dia) == 4 and all(d["cache"]["status"] == "cached" for d in dia)


def test_ms2_results_and_chromatograms(env):
    c = env
    r = c.post("/api/quant/autopick", json={}).json()
    assert r["integrated"] == 16 and not r["skipped"]
    rows = c.get("/api/results/transitions").json()["rows"]
    ms2 = [x for x in rows if x["level"] == "ms2"]
    assert ms2 and all(x["area"] > 0 for x in ms2)
    assert {x["transition"][0] for x in ms2} == {"y"}

    pre = _precursor(c)                                  # co-eluting Asp 2+, apart in 1/K0
    ms1 = c.post(f"/api/quant/{pre['id']}/chromatograms", json={}).json()
    assert ms1["level"] == "ms1" and [t["label"] for t in ms1["replicates"][0]["traces"]] == ["M", "M+1", "M+2"]
    ch = c.post(f"/api/quant/{pre['id']}/chromatograms", json={"level": "ms2", "im_box": True}).json()
    assert ch["level"] == "ms2" and len(ch["replicates"]) == 4
    rep = ch["replicates"][0]
    want = [t["label"] for t in pre["transitions"] if t["level"] == "ms2"]
    assert [t["label"] for t in rep["traces"]] == want and all(t["level"] == "ms2" for t in rep["traces"])
    w = rep["window"]
    assert w["kind"] == "dia" and w["isolation_width"] == 15.0
    assert w["mobility_low"] < 0.955 < w["mobility_high"]
    # Each window has its own RT axis: sparser than the MS1 one.
    assert len(rep["traces"][0]["rt"]) < len(ms1["replicates"][0]["traces"][0]["rt"])
    assert max(rep["traces"][0]["intensity"]) > 0


def test_add_fragment_transitions_with_undo(env):
    c = env
    pre = _precursor(c, group=0, molecule=0, index=0)
    before = [t for t in pre["transitions"] if t["level"] == "ms2"]
    r = c.post("/api/project/fragments", json={
        "base_rev": _rev(c), "precursor_ids": [pre["id"]], "ion_types": ["b", "y"],
        "charges": [1, 2, 3], "level": "ms2", "min_ordinal": 2}).json()
    after = _precursor(c, group=0, molecule=0, index=0)
    added = [t for t in after["transitions"] if t["level"] == "ms2"][len(before):]
    # b2..b8 and y2..y8 at 1+ and 2+ (3+ is above the precursor's charge), minus the y ions it had.
    assert r["added"] == len(added) == 2 * 7 * 2 - len(before)
    assert all(t["mz"] > 0 and t["ion"]["charge"] in (1, 2) for t in added)
    slots = [t["slot"] for t in after["transitions"] if t["level"] == "ms2" and t["slot"] is not None]
    assert sorted(slots) == list(range(8))               # one colour per slot, at most 8
    assert c.get("/api/project/status").json()["undo_label"].startswith("Add MS2 fragments")
    again = c.post("/api/project/fragments", json={
        "base_rev": _rev(c), "precursor_ids": [pre["id"]], "ion_types": ["b", "y"],
        "charges": [1, 2], "level": "ms2", "min_ordinal": 2}).json()
    assert again["added"] == 0 and again["skipped"][0]["reason"].startswith("no new")

    c.post("/api/project/undo")
    assert [t["id"] for t in _precursor(c, 0, 0, 0)["transitions"]] == [t["id"] for t in pre["transitions"]]

    rep = c.post("/api/project/fragments", json={
        "base_rev": _rev(c), "precursor_ids": [pre["id"]], "ion_types": ["y"], "level": "ms2",
        "above_precursor": True, "replace": True, "mz_max": 700}).json()
    now = [t for t in _precursor(c, 0, 0, 0)["transitions"] if t["level"] == "ms2"]
    assert rep["added"] == len(now) and all(pre["mz"] < t["mz"] <= 700 for t in now)
    c.post("/api/project/undo")

    assert c.post("/api/project/fragments", json={"base_rev": _rev(c), "precursor_ids": ["p_nope"]}).status_code == 404
    assert c.post("/api/project/fragments", json={"base_rev": _rev(c) - 1, "precursor_ids": [pre["id"]]}).status_code == 409
