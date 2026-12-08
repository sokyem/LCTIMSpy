"""Results tables and statistics: replicate CV, condition comparison, isomer comparison.

``precursor_table`` joins integration results to the document: one row per
(precursor, replicate), carrying the isomer's own peak (or NaNs when it has
none), with names, condition and exclusion. Every statistic below starts from
that table and leaves out excluded peaks and replicates.

* ``replicate_summary``  n, mean, SD and CV% of each metric per precursor (and condition).
* ``group_comparison``   log2 fold change of each condition against the control,
                         Welch t-test on log2 values (one-way ANOVA alongside when
                         there are more than two conditions), Benjamini-Hochberg q.
* ``isomer_comparison``  per isomer pair of a group: ΔRT, Δ1/K0, ΔCCS, chromatographic
                         resolution and area ratio, paired across replicates, with a
                         one-sample t-test of Δ1/K0 against zero.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..project.model import Project, split_peakset_key

PRECURSOR_COLUMNS = [
    "group_id", "group", "molecule_id", "molecule", "isomer_label", "precursor_id", "charge",
    "adduct", "mz", "replicate_id", "replicate", "condition_id", "condition", "peak_id",
    "peak_source", "excluded", "total_area", "height", "idotp", "ppm_error", "apex_rt", "fwhm",
    "mean_im", "apex_im", "ccs", "rank", "truncated", "normalized_area",
]
TRANSITION_COLUMNS = [
    "group", "molecule", "precursor_id", "charge", "transition_id", "transition", "kind", "level",
    "transition_mz", "replicate_id", "replicate", "peak_id", "area", "height", "background",
    "apex_rt", "fwhm", "mean_im", "apex_im", "ccs", "ppm_error", "n_points", "truncated",
]
METRICS = ("total_area", "normalized_area", "apex_rt", "fwhm", "mean_im", "apex_im", "ccs",
           "idotp", "ppm_error")


def precursor_table(project: Project, results: dict[str, dict]) -> pd.DataFrame:
    """One row per (precursor, replicate); ``results`` maps peak set key -> result dict."""
    by_pr: dict[tuple[str, str], dict] = {}
    for res in results.values():
        for r in res["precursors"]:
            k = (r["precursor_id"], r["replicate_id"])
            if k not in by_pr or r["total_area"] > by_pr[k]["total_area"]:
                by_pr[k] = r
    peaks = {pk.id: pk for ks in project.peaksets.values() for pk in ks}
    conds = {c.id: c for c in project.conditions}
    rows = []
    for g in project.groups:
        for m in g.molecules:
            for p in m.precursors:
                for rep in project.replicates:
                    r = by_pr.get((p.id, rep.id))
                    pk = peaks.get(r["peak_id"]) if r else None
                    c = conds.get(rep.condition_id)
                    row = {
                        "group_id": g.id, "group": g.label, "molecule_id": m.id, "molecule": m.name,
                        "isomer_label": m.isomer_label, "precursor_id": p.id, "charge": p.charge,
                        "adduct": p.adduct, "mz": p.mz, "replicate_id": rep.id,
                        "replicate": rep.name, "condition_id": rep.condition_id,
                        "condition": c.name if c else None,
                        "peak_id": r["peak_id"] if r else None,
                        "peak_source": pk.source if pk else None,
                        "excluded": bool(rep.excluded or (pk.excluded if pk else False)),
                    }
                    for col in ("total_area", "height", "idotp", "ppm_error", "apex_rt", "fwhm",
                                "mean_im", "apex_im", "ccs", "rank", "truncated"):
                        row[col] = r[col] if r else np.nan
                    rows.append(row)
    df = pd.DataFrame(rows, columns=PRECURSOR_COLUMNS)
    df["normalized_area"] = normalized_areas(df, project.settings.normalization)
    return df


def transition_table(project: Project, results: dict[str, dict]) -> pd.DataFrame:
    trans = {}
    for g in project.groups:
        for m in g.molecules:
            for p in m.precursors:
                for t in p.transitions:
                    trans[t.id] = (g, m, p, t)
    names = {r.id: r.name for r in project.replicates}
    rows = []
    for res in results.values():
        for r in res["transitions"]:
            if r["transition_id"] not in trans:
                continue
            g, m, p, t = trans[r["transition_id"]]
            rows.append({"group": g.label, "molecule": m.name, "precursor_id": p.id,
                         "charge": p.charge, "transition": t.label, "kind": t.kind, "level": t.level,
                         "transition_mz": t.mz, "replicate": names.get(r["replicate_id"]),
                         **{k: r[k] for k in r if k in TRANSITION_COLUMNS}})
    return pd.DataFrame(rows, columns=TRANSITION_COLUMNS)


def normalized_areas(df: pd.DataFrame, method: str) -> pd.Series:
    """Areas scaled per replicate so that replicates are comparable.

    ``median``: every replicate's median log2 area moved to the overall median.
    ``total``: every replicate's summed area (of the project's precursors)
    scaled to the mean sum. ``none``: unchanged.
    """
    area = df["total_area"].astype(float)
    ok = (area > 0) & ~df["excluded"].astype(bool)
    if method == "none" or not ok.any():
        return area
    if method == "median":
        logs = np.log2(area.where(ok))
        per = logs.groupby(df["replicate_id"]).median()
        shift = per.median() - per
        return area * np.exp2(df["replicate_id"].map(shift).fillna(0.0))
    if method == "total":
        per = area.where(ok).groupby(df["replicate_id"]).sum()
        factor = per.mean() / per
        return area * df["replicate_id"].map(factor).fillna(1.0)
    raise ValueError(f"unknown normalization {method!r}")


def _included(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["excluded"].astype(bool)]


def replicate_summary(df: pd.DataFrame, metrics=("total_area", "apex_rt", "mean_im", "ccs"),
                      by_condition: bool = True) -> pd.DataFrame:
    """n, mean, SD and CV% of each metric per precursor (and condition)."""
    keys = ["group", "molecule", "isomer_label", "precursor_id", "charge", "adduct", "mz"]
    if by_condition:
        keys.append("condition")
    d = _included(df).copy()
    if by_condition:
        d["condition"] = d["condition"].fillna("")
    rows = []
    for k, sub in d.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, k))
        for metric in metrics:
            v = sub[metric].astype(float).dropna()
            if metric in ("total_area", "normalized_area"):
                v = v[v > 0]
            mean = float(v.mean()) if len(v) else np.nan
            sd = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            row[f"{metric}_n"] = int(len(v))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_cv"] = 100 * sd / abs(mean) if mean and math.isfinite(sd) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaNs stay NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        from statsmodels.stats.multitest import multipletests

        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def group_comparison(df: pd.DataFrame, project: Project, metric: str = "normalized_area",
                     control_id: str | None = None) -> pd.DataFrame:
    """Each condition against the control, per precursor (see the module docstring)."""
    conds = [c for c in project.conditions]
    if len(conds) < 2:
        raise ValueError("a group comparison needs at least two conditions")
    control = next((c for c in conds if c.id == control_id), None) \
        or next((c for c in conds if c.is_control), None) or conds[0]
    d = _included(df)
    d = d[d[metric].astype(float) > 0]
    rows = []
    for pid, sub in d.groupby("precursor_id", sort=False):
        first = sub.iloc[0]
        logs = {c.id: np.log2(sub.loc[sub["condition_id"] == c.id, metric].astype(float).to_numpy())
                for c in conds}
        present = [v for v in logs.values() if len(v) >= 2]
        anova_p = float(sps.f_oneway(*present).pvalue) if len(conds) > 2 and len(present) >= 3 else np.nan
        a = logs[control.id]
        for c in conds:
            if c.id == control.id:
                continue
            b = logs[c.id]
            p = (float(sps.ttest_ind(b, a, equal_var=False).pvalue)
                 if len(a) >= 2 and len(b) >= 2 else np.nan)
            rows.append({
                "group_id": first["group_id"], "group": first["group"],
                "molecule_id": first["molecule_id"], "molecule": first["molecule"],
                "isomer_label": first["isomer_label"], "precursor_id": pid,
                "charge": first["charge"], "adduct": first["adduct"],
                "control_id": control.id, "control": control.name,
                "condition_id": c.id, "condition": c.name,
                "n_control": len(a), "n_condition": len(b),
                "log2_fc": float(b.mean() - a.mean()) if len(a) and len(b) else np.nan,
                "p_value": p, "anova_p": anova_p})
    out = pd.DataFrame(rows)
    if len(out):
        out["q_value"] = bh(out["p_value"].to_numpy())
        out["neg_log10_p"] = -np.log10(out["p_value"].astype(float))
    return out


def isomer_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Per isomer pair (same group and charge+adduct), paired across replicates."""
    d = _included(df)
    rows = []
    for (gid, charge, adduct), sub in d.groupby(["group_id", "charge", "adduct"], sort=False):
        mols = list(dict.fromkeys(sub["molecule_id"]))
        for ma, mb in combinations(mols, 2):
            a = sub[sub["molecule_id"] == ma].set_index("replicate_id")
            b = sub[sub["molecule_id"] == mb].set_index("replicate_id")
            reps = [r for r in a.index.intersection(b.index)
                    if np.isfinite(a.at[r, "apex_rt"]) and np.isfinite(b.at[r, "apex_rt"])]
            a, b = a.loc[reps], b.loc[reps]
            d_rt = (b["apex_rt"] - a["apex_rt"]).astype(float)
            d_im = (b["mean_im"] - a["mean_im"]).astype(float)
            d_ccs = (b["ccs"] - a["ccs"]).astype(float)
            res = 1.18 * d_rt.abs() / (a["fwhm"] + b["fwhm"]).astype(float)
            ratio = (b["total_area"] / a["total_area"]).astype(float)
            ok_im = d_im.dropna()
            p = (float(sps.ttest_1samp(ok_im, 0.0).pvalue)
                 if len(ok_im) >= 2 and ok_im.std(ddof=1) > 0 else np.nan)
            rows.append({
                "group_id": gid, "group": sub["group"].iloc[0], "charge": charge, "adduct": adduct,
                "isomer_a": a["molecule"].iloc[0] if len(a) else sub.loc[sub.molecule_id == ma, "molecule"].iloc[0],
                "isomer_b": b["molecule"].iloc[0] if len(b) else sub.loc[sub.molecule_id == mb, "molecule"].iloc[0],
                "n": len(reps),
                "delta_rt_mean": d_rt.mean(), "delta_rt_sd": d_rt.std(ddof=1),
                "delta_im_mean": d_im.mean(), "delta_im_sd": d_im.std(ddof=1),
                "delta_ccs_mean": d_ccs.mean(), "delta_ccs_sd": d_ccs.std(ddof=1),
                "resolution_mean": res.mean(), "area_ratio_mean": ratio.mean(),
                "delta_im_p": p})
    return pd.DataFrame(rows)


def keys_for(project: Project, group_ids=None, precursor_ids=None, replicate_ids=None,
             include_excluded: bool = False) -> list[str]:
    """Every peak set key of the project, optionally narrowed."""
    from ..project.model import peakset_key

    keys = []
    for g in project.groups:
        if group_ids and g.id not in group_ids:
            continue
        akeys = []
        for m in g.molecules:
            for p in m.precursors:
                if precursor_ids and p.id not in precursor_ids and m.id not in precursor_ids:
                    continue
                if p.adduct_key not in akeys:
                    akeys.append(p.adduct_key)
        for akey in akeys:
            for r in project.replicates:
                if replicate_ids and r.id not in replicate_ids:
                    continue
                if r.excluded and not include_excluded:
                    continue
                keys.append(peakset_key(g.id, akey, r.id))
    return keys


def replicate_of(key: str) -> str:
    return split_peakset_key(key)[2]
