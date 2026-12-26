"""Phases S1-S3 through the API (real worker): preview, add, MS2 sites, CID-TIMS pairing."""

import os

import pytest
from fastapi.testclient import TestClient

from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.discovery.synthetic import Scenario, SyntheticFrameSource, write_synthetic_d
from LCTIMSpy.server.app import create_app
from LCTIMSpy.server.settings import ServerSettings
from tests.api.test_discovery_api import AUTH, REPO, TOKEN, wait_job
from tests.unit.test_cid_confirm import _shifted
from tests.unit.test_isoforms import SEQ, species


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("isoforms_api")
    mp = pytest.MonkeyPatch()
    mp.setenv("PYTHONPATH", str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    settings = ServerSettings(cache_dir=root / "cache", state_dir=root / "state",
                              scratch_dir=root / "scratch", token=TOKEN)
    paths = []
    for i, jitter in enumerate((0.0, 0.03)):
        sc = Scenario(species(jitter), n_frames=300, seconds_per_frame=1.0, msms_every=3, seed=i)
        d = write_synthetic_d(root / "data", f"run{i}.d", sc)
        extract_to_cache(d, cache=Cache(settings.cache_dir), frame_source=SyntheticFrameSource(sc))
        paths.append(d)
    # A CID-TIMS run of the same sample, 0.4 min later on the gradient (not a replicate).
    sc = Scenario(_shifted(species(), 0.4), n_frames=300, seconds_per_frame=1.0, seed=7,
                  in_source_cid=True, cid_yield=0.4, site_mobility_shift=0.03)
    d = write_synthetic_d(root / "data", "cid.d", sc)
    extract_to_cache(d, cache=Cache(settings.cache_dir), frame_source=SyntheticFrameSource(sc))
    paths.append(d)
    with TestClient(create_app(settings), headers=AUTH) as c:
        ids = [c.post("/api/datasets", json={"path": str(p)}).json()["id"] for p in paths]
        yield c, ids[:-1], ids[-1]
    mp.undo()


def test_preview_needs_runs_in_the_project(client):
    c, _, _ = client
    c.post("/api/project/new", json={"name": "empty"})
    r = c.post("/api/isoforms/preview", json={"text": SEQ})
    assert r.status_code == 409 and r.json()["detail"]["error"] == "no_runs"
    assert c.get("/api/isoforms/previews/0123456789ab").status_code == 404
    assert c.get("/api/isoforms/previews/..%2Fx").status_code == 404


def test_preview_then_add(client):
    c, ids, _ = client
    status = c.post("/api/project/new", json={"name": "isoforms"}).json()
    status = c.post("/api/project/replicates", json={"base_rev": status["rev"], "dataset_ids": ids}).json()
    job = c.post("/api/isoforms/preview", json={"text": f"{SEQ} 2+ 3+\nVYPBGAGVK", "charges": [2]}).json()
    job = wait_job(c, job["id"], timeout=300)
    assert job["state"] == "done", job.get("error")
    pid = job["result"]["preview_id"]
    prev = c.get(f"/api/isoforms/previews/{pid}").json()
    ok, bad = prev["sequences"]
    assert "no defined mass" in bad["error"]
    groups = {g["key"]: g for g in ok["groups"]}
    assert len(groups["native"]["peaks"]) == 2 and len(groups["deamidated"]["peaks"]) == 2
    assert set(prev["runs"]) == set(ids)

    # Leave out the succinimide; keep only the first deamidated peak.
    rev = c.get("/api/project/status").json()["rev"]
    out = c.post("/api/isoforms/add", json={"base_rev": rev, "preview_id": pid, "selection": {
        "0/succinimide-N": [], "0/deamidated": ["P1"]}}).json()
    assert len(out["group_ids"]) == 2 and out["integrated"] > 0 and out["can_undo"]
    project = c.get("/api/project").json()["project"]
    deam = next(g for g in project["groups"] if g["origin"]["key"] == "deamidated")
    assert [m["isomer_label"] for m in deam["molecules"]] == ["P1"]
    native = next(g for g in project["groups"] if g["origin"]["key"] == "native")
    rows = c.get("/api/results/precursors").json()["rows"]
    p2 = [r for r in rows if r["molecule"].endswith("native P2") and r["charge"] == 2]
    assert len(p2) == 2 and all(r["total_area"] > 0 for r in p2)     # integrated in both runs
    assert len(native["molecules"]) == 2

    # Stale revision: refused; nothing chosen: refused.
    stale = c.post("/api/isoforms/add", json={"base_rev": rev, "preview_id": pid})
    assert stale.status_code == 409
    rev = c.get("/api/project/status").json()["rev"]
    none = c.post("/api/isoforms/add", json={"base_rev": rev, "preview_id": pid, "selection": {
        f"0/{k}": [] for k in groups} | {"1/native": []}})
    assert none.status_code == 422

    # One undo removes both groups and their peaks.
    c.post("/api/project/undo")
    assert c.get("/api/project").json()["project"]["groups"] == []


def _added_project(c, ids, name):
    status = c.post("/api/project/new", json={"name": name}).json()
    status = c.post("/api/project/replicates", json={"base_rev": status["rev"], "dataset_ids": ids}).json()
    job = wait_job(c, c.post("/api/isoforms/preview", json={"text": SEQ}).json()["id"], timeout=300)
    rev = c.get("/api/project/status").json()["rev"]
    return c.post("/api/isoforms/add", json={"base_rev": rev,
                                             "preview_id": job["result"]["preview_id"]}).json()


def test_sites_job_staleness_and_persistence(client, tmp_path):
    c, ids, _ = client
    added = _added_project(c, ids, "sites")
    project = c.get("/api/project").json()["project"]
    deam = next(g for g in project["groups"] if g["origin"]["key"] == "deamidated")
    assert c.post("/api/sites/compute", json={"group_ids": ["nope"]}).status_code == 404
    bad = c.post("/api/sites/compute", json={"group_ids": [deam["id"]], "references": {deam["id"]: "m_x"}})
    assert bad.status_code == 422
    assert c.get(f"/api/sites/{deam['id']}").status_code == 404

    job = wait_job(c, c.post("/api/sites/compute", json={}).json()["id"], timeout=300)
    assert job["state"] == "done", job.get("error")
    assert job["result"]["merged"] == len(added["group_ids"])
    res = c.get(f"/api/sites/{deam['id']}").json()
    assert not res["stale"] and res["mode"] == "isoasp"
    assert 4 in res["comparisons"][0]["localization"]["bracket"]["residue_index"]
    listing = {x["group_id"]: x for x in c.get("/api/sites").json()}
    assert listing[deam["id"]]["sites"][0]["confidence"] in ("high", "moderate")

    # Editing a peak of the group makes its result stale (kept, flagged).
    project = c.get("/api/project").json()["project"]
    key = next(k for k in project["peaksets"] if k.startswith(deam["id"]))
    peak = project["peaksets"][key][0]
    rev = c.get("/api/project/status").json()["rev"]
    c.post("/api/project/ops", json={"base_rev": rev, "ops": [
        {"op": "set", "id": peak["id"], "field": "rt_end", "value": peak["rt_end"] + 0.05}]})
    assert c.get(f"/api/sites/{deam['id']}").json()["stale"] is True
    c.post("/api/project/undo")
    assert c.get(f"/api/sites/{deam['id']}").json()["stale"] is False

    # Saved next to the project; back after reopening.
    path = tmp_path / "sites.lctims"
    c.post("/api/project/save", json={"path": str(path)})
    assert (tmp_path / "sites.lctims.data" / "sites.json").is_file()
    c.post("/api/project/close", json={})
    c.post("/api/project/open", json={"path": str(path)})
    assert c.get(f"/api/sites/{deam['id']}").json()["stale"] is False


def test_cid_pairing_through_ops(client):
    c, ids, cid = client
    _added_project(c, ids, "cid")
    project = c.get("/api/project").json()["project"]
    deam = next(g for g in project["groups"] if g["origin"]["key"] == "deamidated")
    r0 = next(r for r in project["replicates"] if r["dataset_id"] == ids[0])
    rev = c.get("/api/project/status").json()["rev"]
    same = c.post("/api/project/ops", json={"base_rev": rev, "ops": [
        {"op": "set", "id": r0["id"], "field": "cid_dataset_id", "value": ids[0]}]})
    assert same.status_code == 422                     # a run cannot be its own CID-TIMS run
    c.post("/api/project/ops", json={"base_rev": rev, "ops": [
        {"op": "set", "id": r0["id"], "field": "cid_dataset_id", "value": cid}]})
    assert [r["id"] for r in c.get("/api/project").json()["project"]["replicates"]] == \
        [r["id"] for r in project["replicates"]]      # the CID run is not a replicate

    job = wait_job(c, c.post("/api/sites/compute", json={"group_ids": [deam["id"]]}).json()["id"],
                   timeout=300)
    assert job["state"] == "done", job.get("error")
    cmp = c.get(f"/api/sites/{deam['id']}").json()["comparisons"][0]
    (res,) = cmp["cid_tims"]
    assert res["dataset_id"] == cid and res["replicate_id"] == r0["id"]
    assert res["verdict"] == "supports", res["summary"]

    # Unpairing changes the inputs: the stored result is stale until recomputed.
    rev = c.get("/api/project/status").json()["rev"]
    c.post("/api/project/ops", json={"base_rev": rev, "ops": [
        {"op": "set", "id": r0["id"], "field": "cid_dataset_id", "value": None}]})
    assert c.get(f"/api/sites/{deam['id']}").json()["stale"] is True
