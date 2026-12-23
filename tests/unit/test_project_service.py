"""Edits as ops with undo/redo, revisions, autosave and recovery, and target parsing."""

import json
import os
from dataclasses import asdict

import pytest

from LCTIMSpy.core.project import Condition, Peak, Replicate, new_id, peakset_key, to_dict
from LCTIMSpy.core.project.ops import OpError, apply_ops
from LCTIMSpy.core.project.store import ProjectService, RevisionConflict
from LCTIMSpy.core.project.targets import parse_targets
from tests.unit.test_project_model import _isoasp_project


def _service(tmp_path, project=None):
    svc = ProjectService(tmp_path / "state")
    if project is not None:
        svc.adopt(project)
    return svc


def test_set_and_undo_restores_the_document():
    p = _isoasp_project()
    before = to_dict(p)
    m = p.groups[0].molecules[0]
    old_mz = m.precursors[0].mz
    inverse = apply_ops(p, [{"op": "set", "id": m.id, "field": "sequence", "value": "VYPDGA-NH2"},
                            {"op": "set", "id": p.groups[0].molecules[1].id, "field": "sequence",
                             "value": "VYPD[isoAsp]GA-NH2"}])
    assert m.precursors[0].mz == pytest.approx(old_mz - 0.984016 / 2, abs=1e-5)
    apply_ops(p, inverse)
    assert to_dict(p) == before


def test_moving_a_peak_makes_it_manual_and_undo_makes_it_auto_again():
    p = _isoasp_project()
    key = next(iter(p.peaksets))
    pk = p.peaksets[key][0]
    pk.source = "auto"
    inverse = apply_ops(p, [{"op": "set", "id": pk.id, "field": "rt_end", "value": 10.6}])
    assert pk.source == "manual" and pk.rt_end == 10.6
    apply_ops(p, inverse)
    assert pk.source == "auto" and pk.rt_end == 10.4


def test_removing_cascades_and_undo_restores_it_all():
    p = _isoasp_project()
    c = Condition(new_id("c"), "ctrl")
    p.conditions.append(c)
    p.replicates[0].condition_id = c.id
    before = to_dict(p)
    g = p.groups[0]
    inverse = apply_ops(p, [{"op": "remove", "id": g.id}, {"op": "remove", "id": c.id}])
    assert not p.groups and not p.peaksets and p.replicates[0].condition_id is None
    apply_ops(p, inverse)
    assert to_dict(p) == before

    # Removing one isomer removes only its peaks.
    iso = g.molecules[1]
    inverse = apply_ops(p, [{"op": "remove", "id": iso.id}])
    assert all(k.molecule_id != iso.id for ks in p.peaksets.values() for k in ks)
    assert all(len(ks) == 1 for ks in p.peaksets.values())
    apply_ops(p, inverse)
    assert to_dict(p) == before


def test_insert_move_settings_and_set_peaks():
    p = _isoasp_project()
    before = to_dict(p)
    r = Replicate(new_id("r"), "ds9", "RH9999")
    key = next(iter(p.peaksets))
    new_peak = Peak(new_id("k"), 12.0, 12.5, p.groups[0].molecules[0].id)
    inverse = apply_ops(p, [
        {"op": "insert", "kind": "replicate", "value": asdict(r), "index": 0},
        {"op": "move", "id": r.id, "index": 2},
        {"op": "insert", "kind": "peak", "parent": key, "value": asdict(new_peak)},
        {"op": "settings", "value": {"background": "linear", "tolerance_value": 5.0}},
        {"op": "set_peaks", "key": key.replace(p.replicates[0].id, r.id), "peaks": []},
    ])
    assert p.replicates[2].id == r.id and p.settings.background == "linear"
    assert p.peaksets[key][-1].id == new_peak.id
    apply_ops(p, inverse)
    assert to_dict(p) == before


@pytest.mark.parametrize("ops, match", [
    ([{"op": "set", "id": "m_nothere", "field": "name", "value": "x"}], "no item"),
    ([{"op": "frobnicate"}], "unknown op"),
    ([{"op": "settings", "value": {"colour": "red"}}], "unknown settings"),
    ([{"op": "settings", "value": {"background": "magic"}}], "background"),
])
def test_bad_ops_change_nothing(ops, match):
    p = _isoasp_project()
    before = to_dict(p)
    with pytest.raises(OpError, match=match):
        apply_ops(p, ops)
    assert to_dict(p) == before


def test_an_edit_that_breaks_isomer_masses_is_rolled_back():
    p = _isoasp_project()
    before = to_dict(p)
    m = p.groups[0].molecules[0]
    with pytest.raises(OpError, match="differ in mass"):
        apply_ops(p, [{"op": "set", "id": m.id, "field": "name", "value": "renamed"},
                      {"op": "set", "id": m.id, "field": "sequence", "value": "VYPEGA"}])
    assert to_dict(p) == before


def test_service_revisions_undo_redo(tmp_path):
    svc = _service(tmp_path, _isoasp_project())
    p = svc.project
    gid = p.groups[0].id
    out = svc.apply(0, [{"op": "set", "id": gid, "field": "label", "value": "A"}])
    assert out["rev"] == 1 and out["can_undo"] and out["ops"][0]["value"] == "A"
    with pytest.raises(RevisionConflict) as err:
        svc.apply(0, [{"op": "set", "id": gid, "field": "label", "value": "B"}])
    assert err.value.live == 1
    svc.apply(1, [{"op": "set", "id": gid, "field": "label", "value": "B"}])
    u = svc.undo()
    assert p.groups[0].label == "A" and u["can_redo"] and u["ops"][0]["value"] == "A"
    svc.redo()
    assert p.groups[0].label == "B"
    svc.undo()
    svc.undo()
    assert p.groups[0].label == "VYPNGA"
    svc.apply(svc.rev, [{"op": "set", "id": gid, "field": "label", "value": "C"}])
    assert not svc.status()["can_redo"]
    with pytest.raises(OpError):
        svc.redo()


def test_save_autosave_and_recovery(tmp_path):
    svc = _service(tmp_path, _isoasp_project())
    path = tmp_path / "study.lctims"
    svc.save(path)
    assert not svc.dirty and path.is_file()
    assert svc.recent()[0]["path"] == str(path)
    gid = svc.project.groups[0].id
    svc.apply(svc.rev, [{"op": "set", "id": gid, "field": "label", "value": "edited"}])
    auto = svc.flush_autosave()
    assert auto == tmp_path / "study.lctims.data" / "autosave.json"
    assert json.loads(auto.read_text())["project"]["groups"][0]["label"] == "edited"
    # The save and the autosave land milliseconds apart, which a loaded machine can stamp
    # with the same mtime; in use they are seconds apart. Make the order explicit.
    later = path.stat().st_mtime + 2
    os.utime(auto, (later, later))

    # A new session finds the autosave newer than the file.
    other = ProjectService(tmp_path / "state")
    opened = other.open(path)
    assert opened["recoverable"] and other.project.groups[0].label == "VYPNGA"
    rec = other.open(path, recover=True)
    assert rec["recovered"] and rec["dirty"] and other.project.groups[0].label == "edited"
    other.save()
    assert not auto.exists() and not other.recoverable(path)
    assert other.close()["open"] is False


def test_close_refuses_unsaved_changes(tmp_path):
    svc = _service(tmp_path, _isoasp_project())
    with pytest.raises(Exception, match="unsaved"):
        svc.close()
    svc.close(discard=True)
    assert svc.project is None


def test_parse_targets_groups_isomers_and_reports_errors():
    text = """
        VYPDGAGVK               # Asp
        VYPD[isoAsp]GAGVK 2+ 3+
        glucose: C6H12O6 [M+Na]
        galactose: C6H12O6 [M+Na]
        500.25 2+
        700.40
        PEPTIDE | PEPTIDX
        LGEYK 2+ banana
    """
    r = parse_targets(text, charges=[2])
    labels = [g["label"] for g in r.groups]
    assert labels == ["VYPDGAGVK", "glucose", "m/z 500.2500", "m/z 700.4000", "PEPTIDE"]
    asp_group = r.groups[0]
    assert [m["isomer_label"] for m in asp_group["molecules"]] == [None, "isoAsp4"]
    assert [p["charge"] for p in asp_group["molecules"][1]["precursors"]] == [2, 3]
    assert r.groups[1]["molecules"][0]["precursors"][0]["adduct"] == "[M+Na]"
    unknown = r.groups[3]["molecules"][0]["precursors"][0]
    assert unknown["charge_assumed"] and len(unknown["transitions"]) == 1
    assert [e["line"] for e in r.errors] == [8, 9]
    assert any("no charge" in n for n in r.notes)


def test_parse_targets_csv_and_insert_into_a_project(tmp_path):
    csv = "name,sequence,charge,group\nA,VYPDGAGVK,2;3,pair\nB,VYPD[isoAsp]GAGVK,2,pair\nC,LGEYK,2,\n"
    r = parse_targets(csv, format="csv")
    assert [len(g["molecules"]) for g in r.groups] == [2, 1] and not r.errors
    svc = _service(tmp_path, _isoasp_project())
    svc.apply(0, [{"op": "insert", "kind": "group", "value": g} for g in r.groups])
    assert len(svc.project.groups) == 3
    svc.undo()
    assert len(svc.project.groups) == 1


def test_csv_targets_carry_expected_rt_and_mobility():
    csv = ("name,mz,charge,group,isomer_label,rt,im\n"
           "A,500.25,2,c1,A,12.3,0.91\nB,500.25,2,c1,B,12.9,\nC,600,2,,,x,\n")
    r = parse_targets(csv, format="csv", group_isomers=False)
    (g,) = r.groups
    a, b = g["molecules"]
    assert a["expected_rt"] == 12.3 and a["precursors"][0]["expected_im"] == 0.91
    assert b["expected_rt"] == 12.9 and b["precursors"][0]["expected_im"] is None
    assert [e["line"] for e in r.errors] == [4]

def test_peakset_keys_follow_replicates_and_charges():
    from LCTIMSpy.core.quant import keys_for

    p = _isoasp_project()
    keys = keys_for(p)
    assert len(keys) == 3 and all(k.split("|")[1] == "2[M+H]" for k in keys)
    p.replicates[1].excluded = True
    assert len(keys_for(p)) == 2
    assert len(keys_for(p, replicate_ids=[p.replicates[0].id])) == 1
    assert keys_for(p)[0] == peakset_key(p.groups[0].id, "2[M+H]", p.replicates[0].id)
