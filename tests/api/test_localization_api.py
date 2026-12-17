"""Phase L4: site localisation and CID-TIMS confirmation through the API (real worker)."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.discovery.synthetic import Scenario, SyntheticFrameSource, write_synthetic_d
from LCTIMSpy.server.app import create_app
from LCTIMSpy.server.settings import ServerSettings
from tests.api.test_discovery_api import AUTH, REPO, TOKEN, wait_job
from tests.unit.test_cid_confirm import PAIR, SEQ, SHIFT, _shifted


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("localization_api")
    mp = pytest.MonkeyPatch()
    mp.setenv("PYTHONPATH", str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    settings = ServerSettings(cache_dir=root / "cache", state_dir=root / "state",
                              scratch_dir=root / "scratch", token=TOKEN)
    dda = Scenario(PAIR, n_frames=420, seconds_per_frame=1.0, msms_every=3)
    cid = Scenario(_shifted(PAIR, SHIFT), n_frames=420, seconds_per_frame=1.0,
                   in_source_cid=True, cid_yield=0.4, site_mobility_shift=0.03)
    paths = {}
    for name, sc in (("dda.d", dda), ("cid.d", cid)):
        paths[name] = write_synthetic_d(root / "data", name, sc)
        extract_to_cache(paths[name], cache=Cache(settings.cache_dir),
                         frame_source=SyntheticFrameSource(sc))
    denovo = root / "denovo.csv"
    denovo.write_text(f"Scan,Peptide,ALC (%),m/z,z,RT\nF1:3,{SEQ},90,536.2933,2,2.0\n",
                      encoding="utf-8")
    with TestClient(create_app(settings), headers=AUTH) as c:
        ds = c.post("/api/datasets", json={"path": str(paths["dda.d"])}).json()
        cid_ds = c.post("/api/datasets", json={"path": str(paths["cid.d"])}).json()
        yield c, ds, cid_ds, denovo
    mp.undo()


@pytest.fixture(scope="module")
def run(client):
    c, ds, cid_ds, _ = client
    job = c.post("/api/discovery/runs", json={
        "dataset_id": ds["id"], "cid_dataset_id": cid_ds["id"],
        "overrides": {"localization_mode": "auto"}}).json()
    job = wait_job(c, job["id"], timeout=300)
    assert job["state"] == "done", job.get("error")
    return job["result"]["run_id"]


def _pair_id(c, run_id):
    cands = c.get(f"/api/discovery/runs/{run_id}").json()["candidates"]
    return next(x["candidate_id"] for x in cands if x["species_b"] and x["status"] == "candidate")


def test_run_localises_and_confirms(client, run):
    c = client[0]
    meta = c.get(f"/api/discovery/runs/{run}").json()["meta"]
    assert meta["cid_tims"]["verdicts"].get("supports", 0) >= 1
    d = c.get(f"/api/discovery/runs/{run}/candidates/{_pair_id(c, run)}").json()
    loc = d["msms"]["localization"]
    assert 3 in loc["bracket"]["residue_index"] and loc["mode"] == "epimer"
    assert d["msms"]["fragment_summary"]["n_changed"] >= 3
    assert d["candidate"]["cid_tims"]["verdict"] == "supports"
    fig = d["figure"]
    assert fig["a"]["peaks"] and fig["b"]["peaks"]
    assert any(p["label"] for p in fig["a"]["peaks"])
    mobs = d["cid_mobilograms"]
    assert mobs and len(mobs) == len(d["candidate"]["cid_tims"]["fragments"])
    seen = [m for m, f in zip(mobs, d["candidate"]["cid_tims"]["fragments"])
            if f["verdict"] in ("differs", "same")]
    assert seen and all(m["a"]["x"] and m["b"]["x"] for m in seen)


def test_report_has_site_and_cid_columns(client, run):
    c = client[0]
    csv = c.get(f"/api/discovery/runs/{run}/report?format=csv").text
    header = csv.splitlines()[0]
    for col in ("site_confidence", "site_bracket", "ladder", "cid_verdict"):
        assert col in header
    assert "supports" in csv


def test_attach_cid_later(client, run):
    c, ds, cid_ds, _ = client
    r = c.post(f"/api/discovery/runs/{run}/cid", json={"dataset_id": ds["id"]})
    assert r.status_code == 422                                   # the DDA run itself
    job = c.post(f"/api/discovery/runs/{run}/cid",
                 json={"dataset_id": cid_ds["id"], "min_rel_mobility_diff": 0.01}).json()
    job = wait_job(c, job["id"], timeout=300)
    assert job["state"] == "done", job.get("error")
    meta = c.get(f"/api/discovery/runs/{run}").json()["meta"]
    assert meta["config"]["cid"]["min_rel_mobility_diff"] == 0.01


def test_same_dataset_as_cid_is_rejected(client):
    c, ds, _, _ = client
    r = c.post("/api/discovery/runs", json={"dataset_id": ds["id"], "cid_dataset_id": ds["id"]})
    assert r.status_code == 422


def test_denovo_preview(client):
    c, _, _, denovo = client
    r = c.post("/api/discovery/denovo-preview", json={"path": str(denovo)}).json()
    assert r == {"engine": "peaks", "total": 1, "with_scan": 1, "above_default_score": 1}
    bad = c.post("/api/discovery/denovo-preview", json={"path": str(Path(denovo).parent / "x.csv")})
    assert bad.status_code == 422
