import json

import pytest

from LCTIMSpy.core import chem
from LCTIMSpy.core.project import (
    IsomerGroup,
    Molecule,
    Peak,
    Project,
    ProjectError,
    Replicate,
    from_dict,
    load_project,
    migrate_session_v1,
    new_id,
    peakset_key,
    save_project,
    to_dict,
    validate,
)
from LCTIMSpy.core.project.model import (
    MAX_SLOTS,
    fragment_transitions,
    make_precursor,
    molecule_mass,
    refresh_masses,
)


def _isoasp_project() -> Project:
    """isoAsp / Asp isomers of one peptide at 2+, three replicates, one peak each."""
    p = Project(new_id("proj"), "isoAsp test")
    g = IsomerGroup(new_id("g"), "VYPNGA")
    for i, seq in enumerate(["VYPDGA", "VYPD[isoAsp]GA"]):
        m = Molecule(new_id("m"), "peptide", seq, sequence=seq, isomer_label=["Asp", "isoAsp"][i], slot=i)
        m.precursors.append(make_precursor(m, 2, n_isotopes=4))
        g.molecules.append(m)
    p.groups.append(g)
    for k in range(3):
        r = Replicate(new_id("r"), f"ds{k}", f"RH59{56 + k}")
        p.replicates.append(r)
        akey = g.molecules[0].precursors[0].adduct_key
        p.peaksets[peakset_key(g.id, akey, r.id)] = [
            Peak(new_id("k"), 10.0, 10.4, g.molecules[0].id),
            Peak(new_id("k"), 11.0, 11.5, g.molecules[1].id, im_start=0.90, im_end=0.95),
        ]
    return p


def test_precursor_masses_and_transitions():
    p = _isoasp_project()
    asp, iso = p.groups[0].molecules
    assert molecule_mass(asp) == pytest.approx(molecule_mass(iso))
    pre = asp.precursors[0]
    assert pre.mz == pytest.approx(chem.precursor_mz(chem.parse_peptide("VYPDGA").neutral_mass, 2))
    assert [t.label for t in pre.transitions] == ["M", "M+1", "M+2", "M+3"]
    assert pre.transitions[1].mz - pre.transitions[0].mz == pytest.approx(chem.NEUTRON / 2)
    # Slots follow expected intensity: M (most intense for this size) gets slot 0.
    assert pre.transitions[0].slot == 0
    assert sorted(t.slot for t in pre.transitions) == [0, 1, 2, 3]


def test_fragments_get_colour_only_for_the_top_eight():
    m = _isoasp_project().groups[0].molecules[0]
    pre = m.precursors[0]
    pre.transitions += fragment_transitions(m, ("b", "y"), (1,))
    from LCTIMSpy.core.project.model import assign_transition_slots
    assign_transition_slots(m, pre)
    slots = [t.slot for t in pre.transitions]
    assert sorted(s for s in slots if s is not None) == list(range(MAX_SLOTS))
    assert slots.count(None) == len(pre.transitions) - MAX_SLOTS


def test_round_trip_through_a_file(tmp_path):
    p = _isoasp_project()
    path = save_project(p, tmp_path / "study")
    assert path.name == "study.lctims"
    q = load_project(path)
    assert to_dict(q) == to_dict(p)
    assert not list(tmp_path.glob("*.tmp"))


def test_validation_catches_bad_documents():
    p = _isoasp_project()
    assert validate(p) == []
    d = to_dict(p)

    bad = json.loads(json.dumps(d))
    bad["groups"][0]["molecules"][1]["sequence"] = "VYPEGA"         # not an isomer any more
    with pytest.raises(ProjectError, match="differ in mass"):
        from_dict(bad)

    bad = json.loads(json.dumps(d))
    key = next(iter(bad["peaksets"]))
    bad["peaksets"][key][0]["molecule_id"] = "m_nothere"
    with pytest.raises(ProjectError, match="not in group"):
        from_dict(bad)

    bad = json.loads(json.dumps(d))
    bad["peaksets"][key][1]["im_end"] = None
    with pytest.raises(ProjectError, match="1/K0 box"):
        from_dict(bad)

    bad = json.loads(json.dumps(d))
    bad["replicates"][1]["id"] = bad["replicates"][0]["id"]
    with pytest.raises(ProjectError, match="duplicate id"):
        from_dict(bad)

    with pytest.raises(ProjectError, match="schema"):
        from_dict({**d, "schema": 99})


def test_refresh_masses_follows_the_definition():
    p = _isoasp_project()
    m = p.groups[0].molecules[0]
    m.precursors[0].transitions += fragment_transitions(m, ("y",), (1,))
    y3 = next(t for t in m.precursors[0].transitions if t.label == "y3+")
    before = (m.precursors[0].mz, y3.mz)
    # Amidate both isomers: precursor and y ions move, and the group stays consistent.
    for mol in p.groups[0].molecules:
        mol.sequence += "-NH2"
    refresh_masses(p)
    assert m.precursors[0].mz - before[0] == pytest.approx(-0.984016 / 2, abs=1e-5)
    assert y3.mz - before[1] == pytest.approx(-0.984016, abs=1e-5)
    assert validate(p) == []


def test_formula_and_mz_molecules():
    g = IsomerGroup(new_id("g"), "hexoses")
    glc = Molecule(new_id("m"), "formula", "glucose", formula="C6H12O6")
    gal = Molecule(new_id("m"), "formula", "galactose", formula="C6H12O6")
    for m in (glc, gal):
        m.precursors.append(make_precursor(m, 1, "[M+Na]"))
        g.molecules.append(m)
    custom = Molecule(new_id("m"), "mz", "unknown 500.25")
    custom.precursors.append(make_precursor(custom, 1, mz=500.25, charge_assumed=True))
    p = Project(new_id("proj"), "mixed", groups=[g, IsomerGroup(new_id("g"), "x", [custom])])
    assert validate(p) == []
    assert glc.precursors[0].mz == pytest.approx(203.052609, abs=1e-5)
    # An m/z with an unknown charge gets only M: its isotope spacing is unknown.
    assert len(custom.precursors[0].transitions) == 1
    with pytest.raises(ProjectError):
        make_precursor(Molecule(new_id("m"), "mz", "no m/z"), 1)


# ---- migration from the v1 GUI session ---------------------------------------------------

SESSION = {
    "version": 1,
    "selected": ["dsA", "dsB", "dsC"],
    "activeSample": "dsA",
    "targets": [
        {"mz": 500.25, "label": None, "enabled": True, "slot": 0},
        {"mz": 700.4, "label": "precursor 2+", "enabled": True, "slot": 1},
    ],
    "windows": [{"start": 0.35, "end": 0.45}, {"start": 0.75, "end": 0.85}],
    "offsets": {"dsB": 0.02},
    "query": {"tolerance": {"value": 0.02, "unit": "Da"}, "mobility_range": [0.9, 0.96],
              "baseline_correction": True, "intensity_threshold": 50},
    "stats": {"metric": "mobility_difference", "min_samples": 2},
    "peptide": {"sequence": "", "charges": [1, 2]},
    "excluded": [{"dataset_id": "dsC", "target_mz": 500.25}],
}
DATASETS = [{"id": "dsA", "name": "RH5956", "group": "isoAsp"},
            {"id": "dsB", "name": "RH5957", "group": "isoAsp"},
            {"id": "dsC", "name": "RH5958", "group": "control"}]


def test_migrate_session_v1(tmp_path):
    p = migrate_session_v1(SESSION, DATASETS)
    assert [r.name for r in p.replicates] == ["RH5956", "RH5957", "RH5958"]
    assert [c.name for c in p.conditions] == ["isoAsp", "control"]
    assert p.settings.tolerance_unit == "Da" and p.settings.tolerance_value == 0.02
    assert p.settings.mobility["intensity_threshold"] == 50
    assert p.settings.stats["min_samples"] == 2

    g500, g700 = p.groups
    assert [m.isomer_label for m in g500.molecules] == ["W1", "W2"]
    assert g500.molecules[0].precursors[0].charge_assumed
    assert g700.molecules[0].precursors[0].charge == 2
    assert not g700.molecules[0].precursors[0].charge_assumed

    rB = p.replicates[1]
    peaks = p.peaksets[peakset_key(g500.id, "1[M+H]", rB.id)]
    assert [(k.rt_start, k.rt_end) for k in peaks] == [(0.37, 0.47), (0.77, 0.87)]   # shifted by the offset
    assert peaks[0].molecule_id == g500.molecules[0].id and peaks[1].molecule_id == g500.molecules[1].id
    assert (peaks[0].im_start, peaks[0].im_end) == (0.9, 0.96)
    rC = p.replicates[2]
    assert all(k.excluded for k in p.peaksets[peakset_key(g500.id, "1[M+H]", rC.id)])
    assert not any(k.excluded for k in p.peaksets[peakset_key(g700.id, "2[M+H]", rC.id)])
    # And it survives a save/load.
    assert to_dict(load_project(save_project(p, tmp_path / "m.lctims"))) == to_dict(p)


def test_migrate_rejects_other_versions():
    with pytest.raises(ProjectError):
        migrate_session_v1({**SESSION, "version": 2}, DATASETS)


def test_cli_import_and_validate(tmp_path, monkeypatch, capsys):
    from LCTIMSpy.cli import main

    monkeypatch.setenv("LCTIMSPY_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data" / "server").mkdir(parents=True)
    (tmp_path / "data" / "server" / "datasets.json").write_text(json.dumps(DATASETS))
    (tmp_path / "s.json").write_text(json.dumps(SESSION))
    out = tmp_path / "imported.lctims"
    assert main(["project", "import-session", str(tmp_path / "s.json"), "-o", str(out)]) == 0
    assert main(["project", "validate", str(out)]) == 0
    assert "2 groups, 4 molecules" in capsys.readouterr().out
    assert load_project(out).replicates[0].name == "RH5956"
    (tmp_path / "broken.lctims").write_text("{}")
    assert main(["project", "validate", str(tmp_path / "broken.lctims")]) == 1
