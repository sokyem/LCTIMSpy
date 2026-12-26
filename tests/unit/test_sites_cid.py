"""Phase S3: CID-TIMS confirmation of the MS2 site on project peaks.

The S1/S2 synthetic family plus an in-source-CID run of the same "sample" (RT shifted
by 0.4 min), in which fragments containing residue 4 of the isomerized species (the
epimer and isoAsp) drift differently. Logic tests only -- not evidence about real isomers.
"""

import pytest

from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.core.project.model import Project, Replicate, from_dict, to_dict, validate
from LCTIMSpy.core.quant.sites import SiteConfig, compare_group, family_seen, group_hash
from LCTIMSpy.discovery.synthetic import Scenario, SyntheticFrameSource, write_synthetic_d
from tests.unit.test_cid_confirm import _shifted
from tests.unit.test_isoforms import found, runs, species  # noqa: F401  (module fixtures)
from tests.unit.test_sites import _group, _runs, project  # noqa: F401

SHIFT = 0.4


@pytest.fixture(scope="module")
def cid_entry(runs, tmp_path_factory):  # noqa: F811
    cache, _ = runs
    root = tmp_path_factory.mktemp("cid")
    sc = Scenario(_shifted(species(), SHIFT), n_frames=300, seconds_per_frame=1.0, seed=7,
                  in_source_cid=True, cid_yield=0.4, site_mobility_shift=0.03)
    return extract_to_cache(write_synthetic_d(root, "cid.d", sc), cache=cache,
                            frame_source=SyntheticFrameSource(sc))


def _compare(project, runs, cid_entry, key):  # noqa: F811
    g = _group(project, key)
    return g, compare_group(project, g, _runs(project, runs), runs[0], SiteConfig(),
                            family_seen(project, g), {"r0": ("cid", cid_entry)})


def test_rt_separated_isomers_supported(project, runs, cid_entry):  # noqa: F811
    _, res = _compare(project, runs, cid_entry, "deamidated")
    cid = res["comparisons"][0]["cid_tims"]
    assert len(cid) == 1 and cid[0]["dataset_id"] == "cid" and cid[0]["replicate_id"] == "r0"
    c = cid[0]
    assert c["rt_map"]["shared"] is False and c["rt_map"]["offset"] == pytest.approx(SHIFT, abs=0.1)
    assert c["verdict"] == "supports", c["summary"]
    differs = [f for f in c["fragments"] if f["verdict"] == "differs"]
    assert differs and all(f["contains_site"] for f in differs)
    assert any(f["verdict"] == "same" and not f["contains_site"] for f in c["fragments"])
    obs = [m for m in c["mobilograms"] if m["a"]["x"]]
    assert obs and len(c["mobilograms"]) == len(c["fragments"])


def test_coeluting_mobility_pair_shares_a_window(project, runs, cid_entry):  # noqa: F811
    _, res = _compare(project, runs, cid_entry, "native")
    c = res["comparisons"][0]["cid_tims"][0]
    assert c["rt_map"]["shared"] is True
    assert c["rt_map"]["offset"] == pytest.approx(SHIFT, abs=0.1)
    assert c["verdict"] == "supports", c["summary"]
    obs = [f for f in c["fragments"] if f["verdict"] in ("differs", "same")]
    assert obs and all((f["verdict"] == "differs") == f["contains_site"] for f in obs)


def test_no_pairing_no_cid_and_hash_follows_pairing(project, runs, cid_entry):  # noqa: F811
    g = _group(project, "deamidated")
    res = compare_group(project, g, _runs(project, runs), runs[0], SiteConfig())
    assert "cid_tims" not in res["comparisons"][0]
    keys = {"r0": "a", "r1": "b"}
    assert group_hash(project, g, keys, SiteConfig()) != \
        group_hash(project, g, keys, SiteConfig(), {"r0": cid_entry.key})


def test_pairing_is_validated():
    p = Project(id="p", name="x", replicates=[Replicate("r0", "ds0", "run0", cid_dataset_id="ds0")])
    assert any("CID-TIMS run must be another dataset" in e for e in validate(p))
    p.replicates[0].cid_dataset_id = "cid"
    assert validate(p) == []
    assert from_dict(to_dict(p)).replicates[0].cid_dataset_id == "cid"


def test_project_files_without_the_pairing_still_open(project):  # noqa: F811
    d = to_dict(project)
    for r in d["replicates"]:
        r.pop("cid_dataset_id", None)
    old = from_dict(d)
    assert [r.cid_dataset_id for r in old.replicates] == [None] * len(old.replicates)
    assert validate(old) == []
