"""The project document through the API: open, auto-pick, results, edits with undo,
statistics, the integrate worker job, targets, chemistry and the quantify CLI."""

import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from LCTIMSpy.server.app import create_app
from LCTIMSpy.server.settings import ServerSettings
from tests.api.test_discovery_api import wait_job
from tests.e2e.demo_server import STUDY_PROJECT, build_study

REPO = Path(__file__).resolve().parents[2]
TOKEN = "t"
AUTH = {"X-LCTIMS-Token": TOKEN}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("project_api")
    mp = pytest.MonkeyPatch()
    mp.setenv("PYTHONPATH", str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    mp.setenv("LCTIMSPY_DATA_DIR", str(root / "home"))
    settings = ServerSettings(cache_dir=root / "cache", state_dir=root / "home" / "server",
                              scratch_dir=root / "scratch", token=TOKEN)
    app = create_app(settings)
    state = app.state.lctims
    path = build_study(root, state.cache, state.registry)
    with TestClient(app, headers=AUTH) as c:
        yield c, path, root, state
    mp.undo()


def _rev(c):
    return c.get("/api/project/status").json()["rev"]


def test_open_pick_and_results(env):
    c, path, _, _ = env
    assert c.get("/api/project").json()["open"] is False
    doc = c.post("/api/project/open", json={"path": str(path)}).json()
    assert doc["rev"] == 0 and len(doc["project"]["replicates"]) == 6
    assert c.post("/api/project/open", json={"path": "x.json"}).status_code == 422

    r = c.post("/api/quant/autopick", json={}).json()
    assert r["picked"] == 24 and r["integrated"] == 24 and not r["skipped"]
    assert r["rev"] == 1 and r["ops"] and all(op["op"] == "set_peaks" for op in r["ops"])
    status = c.get("/api/project/status").json()
    assert status["undo_label"].startswith("Auto-pick") and status["dirty"]

    rows = c.get("/api/results/precursors").json()["rows"]
    assert len(rows) == 48 and all(x["total_area"] > 0 for x in rows)
    assert all(x["idotp"] > 0.95 for x in rows)
    wide = c.get("/api/results/precursors", params={"pivot": True, "metric": "ccs"}).json()
    assert len(wide["rows"]) == 8 and wide["replicates"][0] == "Cont_1"
    assert all(isinstance(wide["rows"][0][name], float) for name in wide["replicates"])
    assert len(c.get("/api/results/transitions").json()["rows"]) == 48 * 3


def test_traces_for_one_precursor(env):
    c, *_ = env
    project = c.get("/api/project").json()["project"]
    pre = project["groups"][1]["molecules"][1]["precursors"][0]          # co-eluting isoAsp 2+
    ch = c.post(f"/api/quant/{pre['id']}/chromatograms", json={"max_points": 200}).json()
    assert len(ch["replicates"]) == 6
    rep = ch["replicates"][0]
    assert [t["label"] for t in rep["traces"]] == ["M", "M+1", "M+2"]
    assert len(rep["traces"][0]["rt"]) <= 200 and len(rep["peaks"]) == 2
    assert rep["results"][0]["precursor_id"] == pre["id"]
    boxed = c.post(f"/api/quant/{pre['id']}/chromatograms", json={"im_box": True}).json()
    assert max(boxed["replicates"][0]["traces"][0]["intensity"]) < max(rep["traces"][0]["intensity"])

    mob = c.post(f"/api/quant/{pre['id']}/mobilograms", json={}).json()["series"]
    assert len(mob) == 12 and all(s["im_box"] for s in mob)
    m = c.post(f"/api/quant/{pre['id']}/rt-im-map",
               json={"replicate_id": rep["replicate_id"], "rt_bins": 40, "im_bins": 30}).json()
    assert len(m["z"]) == 30 and len(m["z"][0]) == 40 and len(m["peaks"]) == 2
    iso = c.post(f"/api/quant/{pre['id']}/isotopes", json={}).json()
    assert iso["labels"] == ["M", "M+1", "M+2"] and iso["expected"][0] == 1.0
    assert len(iso["replicates"]) == 6 and iso["replicates"][0]["idotp"] > 0.95
    assert c.post("/api/quant/p_nothere/chromatograms", json={}).status_code == 404


def test_edit_makes_results_stale_and_undo_brings_them_back(env):
    c, *_ = env
    project = c.get("/api/project").json()["project"]
    key, peaks = next(iter(project["peaksets"].items()))
    rev = _rev(c)
    r = c.post("/api/project/ops", json={"base_rev": rev, "ops": [
        {"op": "set", "id": peaks[0]["id"], "field": "rt_end", "value": peaks[0]["rt_end"] + 0.05}]})
    assert r.status_code == 200 and r.json()["rev"] == rev + 1
    stale = c.post("/api/project/ops", json={"base_rev": rev, "ops": [
        {"op": "set", "id": peaks[0]["id"], "field": "note", "value": "x"}]})
    assert stale.status_code == 409 and stale.json()["live_rev"] == rev + 1
    bad = c.post("/api/project/ops", json={"base_rev": rev + 1, "ops": [{"op": "nope"}]})
    assert bad.status_code == 422

    rows = c.get("/api/results/precursors").json()["rows"]
    assert sum(x["total_area"] is None for x in rows) == 2          # both isomers' rows of that set
    project = c.get("/api/project").json()["project"]
    assert project["peaksets"][key][0]["source"] == "manual"

    u = c.post("/api/project/undo").json()
    assert u["ops"][0]["field"] in ("rt_end", "source")
    rows = c.get("/api/results/precursors").json()["rows"]
    assert all(x["total_area"] is not None for x in rows)
    c.post("/api/project/redo")
    assert c.post("/api/quant/integrate", json={"scope": {"replicate_ids": [key.split("|")[2]]}}
                  ).json()["integrated"] == 4
    rows = c.get("/api/results/precursors").json()["rows"]
    assert all(x["total_area"] is not None for x in rows)



def test_stale_only_integrates_just_the_edited_peak_sets(env):
    c, *_ = env
    project = c.get("/api/project").json()["project"]
    (key, peaks), (other, _) = list(project["peaksets"].items())[:2]
    body = {"scope": {"keys": [key, other, "g_nothere|2[M+H]|r_x"]}, "stale_only": True}
    assert c.post("/api/quant/integrate", json=body).json()["integrated"] == 0
    c.post("/api/project/ops", json={"base_rev": _rev(c), "ops": [
        {"op": "set", "id": peaks[0]["id"], "field": "rt_start", "value": peaks[0]["rt_start"] - 0.02}]})
    assert c.post("/api/quant/integrate", json=body).json()["integrated"] == 1
    c.post("/api/project/undo")                       # the old bounds' results were replaced
    assert c.post("/api/quant/integrate", json=body).json()["integrated"] == 1
    rows = c.get("/api/results/precursors").json()["rows"]
    assert all(x["total_area"] is not None for x in rows)

def test_statistics_and_export(env):
    c, *_ = env
    groups = c.post("/api/stats/groups", json={"metric": "total_area"}).json()["rows"]
    assert len(groups) == 8
    up = [g for g in groups if g["molecule"] == "VYPD[isoAsp]GAGVK"]
    assert all(1.6 < g["log2_fc"] < 2.4 and g["p_value"] < 0.01 for g in up)
    reps = c.post("/api/stats/replicates", json={}).json()["rows"]
    assert len(reps) == 16 and all(r["apex_rt_n"] == 3 for r in reps)
    iso = c.post("/api/stats/isomers").json()["rows"]
    assert len(iso) == 4
    csv = c.post("/api/results/export", json={"table": "groups", "metric": "normalized_area"})
    assert csv.status_code == 200 and csv.text.startswith("group_id,group,molecule_id,molecule")
    control = next(g["condition_id"] for g in groups)            # the non-control condition
    flipped = c.post("/api/results/export", json={"table": "groups", "control_id": control}).text
    assert ",Stressed,c_" in flipped.splitlines()[1] and ",Control," in flipped.splitlines()[1]
    assert c.post("/api/results/export", json={"table": "groups", "metric": "bogus"}).status_code == 422
    tsv = c.post("/api/results/export", json={"table": "precursors", "format": "tsv", "pivot": True})
    assert "\tCont_1\t" in tsv.text.splitlines()[0]


def test_msms_spectra_and_annotation(env):
    c, *_ = env
    doc = c.get("/api/project").json()["project"]
    group = doc["groups"][0]                                  # VYPDGAGVK: isomers apart in RT
    asp, iso = group["molecules"]
    pid = iso["precursors"][0]["id"]                          # isoAsp 2+
    r = c.get(f"/api/msms/{pid}/spectra").json()
    spectra = r["spectra"]
    assert r["extracted"] == 6 and spectra
    # Each spectrum belongs to the isomer whose RT peak holds it.
    mine = [s for s in spectra if s["molecule_id"] == iso["id"]]
    theirs = [s for s in spectra if s["molecule_id"] == asp["id"]]
    assert mine and theirs
    assert max(s["rt"] for s in mine) < min(s["rt"] for s in theirs)    # isoAsp elutes first
    assert all(not s["ambiguous"] for s in mine + theirs)
    assert {s["replicate"] for s in mine} == {"Cont_1", "Cont_2", "Cont_3", "Stre_1", "Stre_2", "Stre_3"}

    best = max((s for s in mine if s["replicate"] == "Cont_1"), key=lambda s: s["intensity"])
    body = {"precursor_id": pid, "replicate_id": best["replicate_id"], "spectrum_id": best["spectrum_id"]}
    a = c.post("/api/msms/annotate", json=body).json()
    assert a["sequence"] == "VYPD[isoAsp]GAGVK" and a["charge"] == 2
    assert a["summary"]["explained_fraction"] > 0.9
    assert a["summary"]["series"]["b"] and a["summary"]["series"]["y"]
    labelled = [p for p in a["peaks"] if p["label"]]
    assert all(abs(p["ppm"]) <= 20 for p in labelled)
    assert {p["label"] for p in labelled} >= {"y1+", "b2+"}
    assert [x["aa"] for x in a["residues"]] == list("VYPDGAGVK") and a["residues"][3]["mods"] == ["isoAsp"]
    # As the other isomer: the same b/y masses (isoAsp and Asp are isobaric fragments too).
    other = c.post("/api/msms/annotate", json={**body, "molecule_id": asp["id"], "ion_types": ["b", "y", "a"],
                                               "losses": ["H2O"]}).json()
    assert other["sequence"] == "VYPDGAGVK" and other["summary"]["explained_fraction"] > 0.9
    assert any(i["ion_type"] == "a" for i in other["ions"])
    assert c.post("/api/msms/annotate", json={**body, "spectrum_id": 10**9}).status_code == 404
    assert c.post("/api/msms/annotate", json={**body, "ion_types": ["q"]}).status_code == 422
    assert c.get("/api/msms/nope/spectra").status_code == 404


def test_save_reopen_keeps_results(env):
    c, path, root, _ = env
    out = root / "saved" / "study_copy.lctims"
    s = c.post("/api/project/save", json={"path": str(out)}).json()
    assert s["dirty"] is False and s["path"] == str(out)
    assert (root / "saved" / "study_copy.lctims.data" / "results_precursors.parquet").is_file()
    c.post("/api/project/close", json={})
    assert c.get("/api/project").json()["open"] is False
    c.post("/api/project/open", json={"path": str(out)})
    rows = c.get("/api/results/precursors").json()["rows"]
    assert all(x["total_area"] is not None for x in rows)
    assert c.get("/api/project/recent").json()[0]["path"] == str(out)


def test_integrate_job_in_a_worker(env):
    c, *_ = env
    c.post("/api/project/new", json={"name": "scratch"})
    c.post("/api/project/close", json={"discard": True})
    out = Path(c.get("/api/project/recent").json()[0]["path"])
    c.post("/api/project/open", json={"path": str(out)})
    job = c.post("/api/jobs/integrate", json={"pick": True}).json()
    assert job["kind"] == "integrate"
    done = wait_job(c, job["id"])
    assert done["state"] == "done", done
    # "done" shows before the job manager's callback has merged the picks into the
    # document; the result gains "merged" once it has.
    deadline = time.monotonic() + 30
    while "merged" not in (done.get("result") or {}) and time.monotonic() < deadline:
        time.sleep(0.1)
        done = c.get(f"/api/jobs/{job['id']}").json()
    assert done["result"]["integrated"] == 24 and done["result"]["merged"] == 24
    status = c.get("/api/project/status").json()
    assert status["undo_label"].startswith("Auto-pick")
    rows = c.get("/api/results/precursors").json()["rows"]
    assert all(x["total_area"] is not None for x in rows)


def test_targets_and_chemistry(env):
    c, *_ = env
    p = c.post("/api/targets/parse", json={"text": "LGEYK 2+\nPEPTIDX"}).json()
    assert len(p["groups"]) == 1 and p["errors"][0]["line"] == 2
    rev = _rev(c)
    added = c.post("/api/targets/add", json={"base_rev": rev, "text": "GLDVSDLK | GLD[isoAsp]VSDLK"}).json()
    assert added["rev"] == rev + 1 and added["ops"][0]["kind"] == "group"
    assert len(c.get("/api/project").json()["project"]["groups"]) == 3

    chem = c.post("/api/chem/precursor", json={"text": "VYPDGAGVK", "charges": [2]}).json()
    assert chem["kind"] == "peptide" and abs(chem["ions"][0]["mz"] - 453.23999) < 1e-4
    assert chem["formula"].startswith("C")
    hexose = c.post("/api/chem/precursor", json={"text": "C6H12O6", "charges": [1],
                                                 "adduct": "[M+Na]"}).json()
    assert abs(hexose["ions"][0]["mz"] - 203.052609) < 1e-5
    ccs = c.post("/api/chem/ccs", json={"mz": 622.029, "charge": 1, "inv_k0": 0.9915}).json()
    back = c.post("/api/chem/ccs", json={"mz": 622.029, "charge": 1, "ccs": ccs["ccs"]}).json()
    assert abs(ccs["ccs"] - 202.96) < 0.3 and abs(back["inv_k0"] - 0.9915) < 1e-9
    assert c.post("/api/chem/ccs", json={"mz": 622.0, "charge": 1}).status_code == 422


def test_replicates_and_session_import(env):
    c, _, _, state = env
    fake = [d for d in state.registry.list() if d.name.startswith("Cont_1")][0]
    rev = _rev(c)
    r = c.post("/api/project/replicates", json={"base_rev": rev, "dataset_ids": [fake.id]}).json()
    assert r["ops"] == [] and r["rev"] == rev                         # already a replicate

    session = {"version": 1, "selected": [fake.id], "targets": [{"mz": 453.24, "label": "precursor 2+"}],
               "windows": [{"start": 1.8, "end": 1.9}, {"start": 2.0, "end": 2.2}]}
    doc = c.post("/api/project/import-session", json={"session": session, "name": "old"}).json()
    assert doc["name"] == "old" and doc["dirty"] and len(doc["project"]["groups"]) == 1
    assert doc["project"]["replicates"][0]["condition_id"] is not None   # from the dataset group


def test_quantify_cli(env, tmp_path):
    from LCTIMSpy.cli import main

    _, path, root, _ = env
    out = tmp_path / "results.csv"
    trans = tmp_path / "transitions.csv"
    code = main(["--cache-dir", str(root / "cache"), "quantify", str(path), "-o", str(out),
                 "--transitions", str(trans), "--autopick"])
    assert code == 0
    import pandas as pd

    df = pd.read_csv(out)
    assert len(df) == 48 and df["total_area"].notna().all()
    assert len(pd.read_csv(trans)) == 144
    assert path.with_name(STUDY_PROJECT) == path


def test_project_paths_follow_the_browse_switch(tmp_path):
    """Opening, saving to and listing paths is off where the filesystem browser is."""
    settings = ServerSettings(cache_dir=tmp_path / "cache", state_dir=tmp_path / "state",
                              scratch_dir=tmp_path / "scratch", token=TOKEN, browse_enabled=False)
    with TestClient(create_app(settings), headers=AUTH) as c:
        c.post("/api/project/new", json={"name": "x"})
        assert c.post("/api/project/save", json={"path": str(tmp_path / "x.lctims")}).status_code == 403
        assert c.post("/api/project/open", json={"path": str(tmp_path / "x.lctims")}).status_code == 403
        assert c.get("/api/project/recent").status_code == 403
        assert not (tmp_path / "x.lctims").exists()


def test_json_safe_drops_non_finite_floats():
    from LCTIMSpy.server.schemas import json_safe

    assert json_safe({"a": float("nan"), "b": [1.0, float("inf"), {"c": 2}], "d": "x"}) == \
        {"a": None, "b": [1.0, None, {"c": 2}], "d": "x"}
