"""Phase L3: CID-TIMS confirmation of the fragments that carry the isomerized site.

A synthetic DDA-PASEF run localises the site; a synthetic in-source-CID run of the same
"sample" (RT shifted) gives every fragment its own 1/K0, with site-containing fragments
of the isomerized species shifted. Logic tests only -- not evidence about real isomers.
"""

import json

import numpy as np
import pytest

from LCTIMSpy.core.chem import PROTON
from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.discovery.candidates import discover
from LCTIMSpy.discovery.cid_confirm import CidConfig, confirm_records
from LCTIMSpy.discovery.denovo_import import sequence_mass
from LCTIMSpy.discovery.features import find_features
from LCTIMSpy.discovery.fragments import fragment_ladder
from LCTIMSpy.discovery.msms import validate_msms
from LCTIMSpy.discovery.pipeline import attach_cid, to_jsonable
from LCTIMSpy.discovery.synthetic import (
    Scenario,
    Species,
    SyntheticFrameSource,
    site_containing,
    write_synthetic_d,
)

SEQ = "GVDAPLKSER"
SITE = 3
MASS = sequence_mass(SEQ, "")
S = dict(rt_sigma=0.08)
SHIFT = 0.4                                    # CID run elutes 0.4 min later


def _extract(root, name, scenario):
    cache = Cache(root / "cache")
    entry = extract_to_cache(write_synthetic_d(root, name, scenario), cache=cache,
                             frame_source=SyntheticFrameSource(scenario))
    return cache, entry


def _shifted(species, dt):
    out = []
    for sp in species:
        d = dict(sp.__dict__)
        d["rt"] = sp.rt + dt
        out.append(Species(**d))
    return out


def _dda_records(root, pair):
    cache, entry = _extract(root, "dda.d", Scenario(pair, n_frames=420, seconds_per_frame=1.0,
                                                     msms_every=3))
    features, _ = find_features(cache, entry)
    candidates, _ = discover(cache, entry, features)
    out = validate_msms(cache, entry, candidates, features)
    return to_jsonable(out.to_dict(orient="records"))


# ---- RT-separated pair -------------------------------------------------------------------------

PAIR = [Species("iso1", MASS, 2, rt=2.0, mobility=0.900, sequence=SEQ, **S),
        Species("iso2", MASS, 2, rt=3.2, mobility=0.903, sequence=SEQ, site=SITE,
                site_effect=1.2, **S)]
LADDER, LABELS = fragment_ladder(SEQ)
Y2 = LADDER[LABELS.index("y2")]                  # site-free fragment hit by an interference


@pytest.fixture(scope="module")
def rt_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("cid_rt")
    records = _dda_records(root, PAIR)
    interference = Species("X", Y2 - PROTON, 1, rt=2.9, mobility=1.20, abundance=4e5,
                           rt_sigma=1.0)
    cid = Scenario(_shifted(PAIR, SHIFT) + [interference], n_frames=420, seconds_per_frame=1.0,
                   in_source_cid=True, cid_yield=0.4, site_mobility_shift=0.03)
    cache, entry = _extract(root, "cid.d", cid)
    return root, records, cache, entry


def _pair(records):
    return next(r for r in records if r["species_b"] is not None and r["status"] == "candidate")


def test_rt_mapping_through_the_surviving_precursor(rt_pair):
    _, records, cache, entry = rt_pair
    out = confirm_records(cache, entry, [dict(_pair(records))], dataset_id="cid")[0]["cid_tims"]
    m = out["rt_map"]
    assert m["method"] == "precursor" and not m["shared"]
    assert m["offset"] == pytest.approx(SHIFT, abs=0.05)
    assert m["a"][2] < m["b"][2]


def test_site_containing_fragments_differ_and_site_free_do_not(rt_pair):
    _, records, cache, entry = rt_pair
    rec = confirm_records(cache, entry, [dict(_pair(records))], dataset_id="cid")[0]
    out = rec["cid_tims"]
    truth = dict(zip(np.round(LADDER, 2), site_containing(SEQ, SITE).astype(bool)))
    observed = [f for f in out["fragments"] if f["verdict"] in ("differs", "same")]
    assert len(observed) >= 6
    for f in observed:
        contains = truth[round(f["mz"], 2)]
        assert f["verdict"] == ("differs" if contains else "same"), f
        assert f["ccs_a"] > 0
    assert out["verdict"] == "supports"
    assert any(f.startswith("CID-TIMS supports") for f in rec["flags"])
    best = rec["msms"]["localization"]["best_segment"]
    assert any(a["best"] and a["segment"] == best for a in out["segment_agreement"])


def test_interference_at_a_fragment_mz_is_rejected(rt_pair):
    _, records, cache, entry = rt_pair
    out = confirm_records(cache, entry, [dict(_pair(records))])[0]["cid_tims"]
    y2 = [f for f in out["fragments"] if abs(f["mz"] - Y2) < 0.01]
    assert y2 and y2[0]["verdict"] == "not co-eluting"


def test_attach_to_a_saved_run(rt_pair, tmp_path):
    root, records, cache, entry = rt_pair
    (tmp_path / "candidates.json").write_text(json.dumps(records), encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    meta = attach_cid(tmp_path, cache, entry, "cid-run", CidConfig())
    assert meta["cid_tims"]["dataset_id"] == "cid-run"
    assert meta["cid_tims"]["verdicts"].get("supports", 0) >= 1
    saved = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    assert all("cid_tims" in r for r in saved)


def test_species_absent_from_the_cid_run(rt_pair, tmp_path_factory):
    _, records, _, _ = rt_pair
    root = tmp_path_factory.mktemp("cid_empty")
    other = Species("other", 1500.0, 2, rt=8.0, mobility=1.0, sequence="PEPTIDEKLMR", **S)
    cache, entry = _extract(root, "cid.d", Scenario([other], n_frames=420, seconds_per_frame=1.0,
                                                     in_source_cid=True))
    out = confirm_records(cache, entry, [dict(_pair(records))])[0]["cid_tims"]
    assert out["verdict"] == "not found"


# ---- IM-only pair: one shared RT window ----------------------------------------------------------

IM_PAIR = [Species("im1", MASS, 2, rt=2.5, mobility=0.88, sequence=SEQ, **S),
           Species("im2", MASS, 2, rt=2.5, mobility=0.95, sequence=SEQ, site=SITE,
                   site_effect=1.2, **S)]


def test_im_only_pair_shows_two_fragment_populations(tmp_path_factory):
    root = tmp_path_factory.mktemp("cid_im")
    records = _dda_records(root, IM_PAIR)
    cache, entry = _extract(root, "cid.d", Scenario(
        _shifted(IM_PAIR, SHIFT), n_frames=420, seconds_per_frame=1.0, in_source_cid=True,
        cid_yield=0.4, site_mobility_shift=0.04))
    out = confirm_records(cache, entry, [dict(_pair(records))])[0]["cid_tims"]
    assert out["rt_map"]["shared"]
    observed = [f for f in out["fragments"] if f["verdict"] in ("differs", "same")]
    assert observed
    truth = dict(zip(np.round(LADDER, 2), site_containing(SEQ, SITE).astype(bool)))
    agree = [f["verdict"] == ("differs" if truth[round(f["mz"], 2)] else "same")
             for f in observed]
    assert np.mean(agree) >= 0.8
    assert out["verdict"] == "supports"
