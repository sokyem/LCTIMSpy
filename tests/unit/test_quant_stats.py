"""Group statistics against independent computations (scipy, a hand-written BH)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from LCTIMSpy.core.project import new_id
from LCTIMSpy.core.project.model import Condition, Project
from LCTIMSpy.core.quant import group_comparison
from LCTIMSpy.core.quant.stats import bh, normalized_areas

CONDS = ("Ctrl", "A", "B")


def _design(seed: int = 7, n_prec: int = 12, n_rep: int = 4):
    """A precursor table: n_prec precursors x 3 conditions x n_rep replicates."""
    rng = np.random.default_rng(seed)
    project = Project(new_id("proj"), "stats")
    project.conditions = [Condition(f"c{i}", c, is_control=i == 0, slot=i) for i, c in enumerate(CONDS)]
    rows = []
    for k in range(n_prec):
        fold = {"Ctrl": 1.0, "A": 2.0 ** (k % 4 - 1), "B": 1.0}
        for ci, cond in enumerate(CONDS):
            for r in range(n_rep):
                rows.append({
                    "group_id": f"g{k}", "group": f"G{k}", "molecule_id": f"m{k}", "molecule": f"M{k}",
                    "isomer_label": None, "precursor_id": f"p{k}", "charge": 2, "adduct": "[M+H]",
                    "replicate_id": f"r{ci}{r}", "condition_id": f"c{ci}", "condition": cond,
                    "excluded": False,
                    "total_area": 1e6 * fold[cond] * rng.lognormal(0, 0.1)})
    df = pd.DataFrame(rows)
    df["normalized_area"] = df["total_area"]
    return project, df


def _bh_by_hand(p):
    """Step-up BH: q_(i) = min over j >= i of p_(j) * m / j."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        q[i] = running
    return q


def test_welch_t_on_log2_and_anova_match_scipy():
    project, df = _design()
    out = group_comparison(df, project, metric="total_area")
    assert len(out) == 12 * 2  # each non-control condition, per precursor
    assert set(out["condition"]) == {"A", "B"} and set(out["control"]) == {"Ctrl"}
    for _, row in out.iterrows():
        sub = df[df["precursor_id"] == row["precursor_id"]]
        logs = {c: np.log2(sub.loc[sub["condition"] == c, "total_area"].to_numpy()) for c in CONDS}
        t = sps.ttest_ind(logs[row["condition"]], logs["Ctrl"], equal_var=False)
        assert row["p_value"] == pytest.approx(t.pvalue, rel=1e-10)
        assert row["log2_fc"] == pytest.approx(logs[row["condition"]].mean() - logs["Ctrl"].mean(), abs=1e-12)
        assert row["anova_p"] == pytest.approx(sps.f_oneway(*logs.values()).pvalue, rel=1e-10)
        assert row["neg_log10_p"] == pytest.approx(-np.log10(row["p_value"]))
        assert row["condition_id"] in ("c1", "c2") and row["molecule_id"] == f"m{row['precursor_id'][1:]}"
    # BH over every test of the table, by hand.
    assert out["q_value"].to_numpy() == pytest.approx(_bh_by_hand(out["p_value"].to_numpy()), rel=1e-12)
    # The planted fold changes come back: A is 2^(k%4-1) times control.
    a = out[out["condition"] == "A"]
    for _, row in a.iterrows():
        k = int(row["precursor_id"][1:])
        assert row["log2_fc"] == pytest.approx(k % 4 - 1, abs=0.3)


def test_control_choice_and_exclusions():
    project, df = _design()
    out = group_comparison(df, project, metric="total_area", control_id="c2")
    assert set(out["control"]) == {"B"} and set(out["condition"]) == {"Ctrl", "A"}
    # An excluded replicate leaves the test; two conditions skip the ANOVA.
    project.conditions = project.conditions[:2]
    df2 = df[df["condition_id"] != "c2"].copy()
    df2.loc[df2.index[0], "excluded"] = True
    out = group_comparison(df2, project, metric="total_area")
    assert out["anova_p"].isna().all()
    first = out[out["precursor_id"] == "p0"].iloc[0]
    assert first["n_control"] == 3 and first["n_condition"] == 4


def test_a_comparison_needs_two_conditions():
    project, df = _design()
    project.conditions = project.conditions[:1]
    with pytest.raises(ValueError, match="two conditions"):
        group_comparison(df, project)


def test_bh_keeps_nans():
    q = bh(np.array([0.01, np.nan, 0.04, 0.03]))
    assert np.isnan(q[1])
    assert q[[0, 2, 3]] == pytest.approx(_bh_by_hand([0.01, 0.04, 0.03]))


def test_normalization_equalises_replicates():
    _, df = _design(n_rep=3)
    # Replicate r01 was loaded twice as much: every area doubled.
    df.loc[df["replicate_id"] == "r01", "total_area"] *= 2
    med = normalized_areas(df, "median")
    logs = np.log2(med).groupby(df["replicate_id"]).median()
    assert logs.max() - logs.min() == pytest.approx(0, abs=1e-9)
    tot = normalized_areas(df, "total")
    sums = tot.groupby(df["replicate_id"]).sum()
    assert sums.max() / sums.min() == pytest.approx(1, abs=1e-9)
    assert (normalized_areas(df, "none") == df["total_area"]).all()
    with pytest.raises(ValueError):
        normalized_areas(df, "quantile")
