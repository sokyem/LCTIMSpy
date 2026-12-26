"""Phase S1: sequence -> Asn/Asp family -> every isomeric peak -> project groups.

Two synthetic DDA-PASEF runs of one "sample" hold a native peptide and a co-eluting
epimer separated only in mobility, two deamidated isomers (isoAsp / Asp at N4) separated
in RT, and the Asn succinimide. Logic tests only -- not evidence about real isomers.
"""

import pytest

from LCTIMSpy.core import chem
from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.core.project.model import Project, split_peakset_key, validate
from LCTIMSpy.core.project.store import ProjectService
from LCTIMSpy.core.quant.isoforms import (
    IsoformConfig,
    IsoformError,
    build_groups,
    isoform_family,
    parse_sequence_line,
    preview,
)
from LCTIMSpy.discovery.synthetic import Scenario, Species, SyntheticFrameSource, write_synthetic_d

SEQ = "VYPNGAGVDK"
FAMILY = {g.key: g for g in isoform_family(SEQ)}
S = dict(rt_sigma=0.05, charge=2)


def species(jitter: float = 0.0) -> list[Species]:
    def sp(name, key, rt, mob, seq, mods="", **kw):
        return Species(name, FAMILY[key].neutral_mass, rt=rt + jitter, mobility=mob,
                       sequence=seq, mods=mods, **{**S, **kw})
    succ = chem.parse_peptide(FAMILY["succinimide-N"].forms[0].sequence)
    return [
        sp("native", "native", 3.0, 0.850, SEQ),
        sp("epimer", "native", 3.0, 0.868, SEQ, abundance=6e4, site=4, site_effect=1.0),
        sp("isoAsp", "deamidated", 2.3, 0.852, "VYPDGAGVDK", abundance=8e4, site=4, site_effect=1.0),
        sp("Asp", "deamidated", 2.8, 0.851, "VYPDGAGVDK", abundance=3e4),
        sp("succinimide", "succinimide-N", 3.6, 0.840, succ.residues, succ.canonical_mods,
           abundance=4e4),
    ]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("isoforms")
    cache = Cache(root / "cache")
    out = []
    for i, jitter in enumerate((0.0, 0.03)):
        sc = Scenario(species(jitter), n_frames=300, seconds_per_frame=1.0, msms_every=3, seed=i)
        entry = extract_to_cache(write_synthetic_d(root, f"run{i}.d", sc), cache=cache,
                                 frame_source=SyntheticFrameSource(sc))
        out.append((f"ds{i}", entry))
    return cache, out


@pytest.fixture(scope="module")
def found(runs):
    cache, entries = runs
    return preview(cache, entries, [f"{SEQ} 2+ 3+"], [2], IsoformConfig())


def test_family_masses_and_sites():
    assert list(FAMILY) == ["native", "deamidated", "succinimide-N", "succinimide-D"]
    native = FAMILY["native"].neutral_mass
    assert FAMILY["deamidated"].neutral_mass - native == pytest.approx(0.984016, abs=1e-5)
    assert FAMILY["succinimide-N"].neutral_mass - native == pytest.approx(-17.026549, abs=1e-5)
    assert FAMILY["succinimide-D"].neutral_mass - native == pytest.approx(-18.010565, abs=1e-5)
    assert FAMILY["deamidated"].sites == [4] and FAMILY["succinimide-D"].sites == [9]
    assert "NG motif" in FAMILY["deamidated"].forms[0].label
    for g in FAMILY.values():          # each form's own sequence gives the group's mass
        for f in g.forms:
            assert chem.parse_peptide(f.sequence).neutral_mass == pytest.approx(g.neutral_mass, abs=1e-6)
    # Two Asn: one deamidated group holding both positional isomers.
    two = {g.key: g for g in isoform_family("NGANSK")}
    assert two["deamidated"].sites == [1, 4] and len(two) == 3
    assert [g.key for g in isoform_family(SEQ, include_family=False)] == ["native"]
    # A residue that already carries a modification is not a site.
    assert isoform_family("VYPN[Deamidated]GAGVK")[1:] == []


def test_sequence_lines():
    assert parse_sequence_line("VYPNGAGVK 2+ 3+", [2]) == ("VYPNGAGVK", [2, 3])
    assert parse_sequence_line("VYPNGAGVK z=2,3", [1]) == ("VYPNGAGVK", [2, 3])
    assert parse_sequence_line("VYPNGAGVK", [3]) == ("VYPNGAGVK", [3])
    with pytest.raises(IsoformError):
        parse_sequence_line("VYPNGAGVK banana", [2])
    with pytest.raises(IsoformError):
        parse_sequence_line("VYPBGAGVK", [2])


def test_every_isomeric_peak_is_found(found):
    item = found["sequences"][0]
    assert item["error"] is None
    groups = {g["key"]: g for g in item["groups"]}
    native = groups["native"]
    # Native and its epimer co-elute: one RT peak, two mobility populations, both runs.
    assert native["primary_charge"] == 2
    assert [p["kept"] for p in native["peaks"]] == [True, True]
    assert all(p["mobility_split"] and p["n_runs"] == 2 for p in native["peaks"])
    lo, hi = native["peaks"]
    assert lo["im"] == pytest.approx(0.850, abs=0.004) and hi["im"] == pytest.approx(0.868, abs=0.004)
    # Deamidated isomers: two RT peaks in elution order.
    deam = groups["deamidated"]["peaks"]
    assert [round(p["rt"], 1) for p in deam] == [2.3, 2.8]
    assert deam[0]["area"] > deam[1]["area"] and not deam[0]["mobility_split"]
    assert len(groups["succinimide-N"]["peaks"]) == 1
    assert groups["succinimide-D"]["peaks"] == [] and groups["succinimide-D"]["flags"]
    # Nothing at 3+ in this sample: the 2+ peaks only.
    assert all(p["charges"] == [2] for p in native["peaks"])


def test_bad_line_is_reported_not_fatal(runs):
    cache, entries = runs
    out = preview(cache, entries[:1], ["VYPBGAGVK", "# a comment", ""], [2],
                  IsoformConfig(include_family=False))
    assert len(out["sequences"]) == 1 and "no defined mass" in out["sequences"][0]["error"]


def test_groups_go_into_the_project_in_one_step(tmp_path, runs, found):
    cache, entries = runs
    by_ds = dict(entries)
    svc = ProjectService(tmp_path / "state", entry_for=by_ds.get, cache=cache)
    svc.adopt(Project(id="proj", name="iso"))
    reps = svc.apply(svc.rev, [{"op": "insert", "kind": "replicate", "value":
                                {"id": f"r{i}", "dataset_id": ds, "name": f"run{i}"}}
                               for i, (ds, _) in enumerate(entries)])
    groups, peaksets, prov = build_groups(SEQ, found["sequences"][0]["groups"],
                                          {ds: f"r{i}" for i, (ds, _) in enumerate(entries)})
    assert len(groups) == 3                   # succinimide-D has no peak
    ops = [{"op": "insert", "kind": "group", "value": g} for g in groups]
    ops += [{"op": "set_peaks", "key": k, "peaks": v} for k, v in peaksets.items()]
    svc.apply(reps["rev"], ops, "Add isoforms")
    project = svc.require()
    assert validate(project) == []
    native = next(g for g in project.groups if g.origin["key"] == "native")
    assert native.label == f"{SEQ} · native (as typed)"
    assert [m.isomer_label for m in native.molecules] == ["P1", "P2"]
    assert native.molecules[0].precursors[0].expected_im == pytest.approx(0.850, abs=0.004)
    assert {p.charge for p in native.molecules[0].precursors} == {2, 3}
    # The co-eluting pair has mobility boxes in each run; the RT pairs do not.
    key = next(k for k in peaksets if k.startswith(native.id) and "|2[" in k)
    boxes = project.peaksets[key]
    assert len(boxes) == 2 and all(p.im_start is not None for p in boxes)
    assert boxes[0].im_end <= boxes[1].im_start
    deam = next(g for g in project.groups if "deamidated" in g.label)
    for k in (k for k in peaksets if k.startswith(deam.id)):
        assert all(p.im_start is None for p in project.peaksets[k])
        assert split_peakset_key(k)[2] in ("r0", "r1")
    assert deam.origin["forms"][0]["position"] == 4 and deam.origin["sequence"] == SEQ
    assert set(prov[deam.id]) == {"P1", "P2"}
    # One undo step removes every group and peak.
    svc.undo()
    assert len(svc.require().groups) == 0
    svc.redo()
    run = svc.quantify(list(peaksets), pick=False)
    assert run["integrated"] == len(peaksets)
