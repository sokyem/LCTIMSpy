"""CID-TIMS confirmation: do fragments that contain the putative site differ in mobility?

On a timsTOF, PASEF fragments inherit their precursor's 1/K0 (fragmentation is after
TIMS). In-source CID ("CID-TIMS") fragments *before* TIMS, so each fragment ion has its
own 1/K0. For an isomer pair, fragments that contain the isomerized residue can differ
in mobility between the two species; fragments without it should not. Given a DDA-PASEF
discovery result and a CID-TIMS run of the same sample on the same LC gradient:

1. **RT mapping**  the intact precursor survives in-source CID: its trace in the CID run
   is matched to species A and B by order and ΔRT (shift <= ``max_rt_shift``). Without a
   precursor trace, the summed trace of the pair's fragments is used. An IM-only pair
   (no RT separation) shares one window.
2. **Fragments**   the ladder fragments of the localisation (each predicted to contain
   the best site or not) -- or, without a ladder, the changed DDA fragments plus as many
   unchanged ones as controls. Each fragment's trace must co-elute with the precursor
   (cosine >= ``min_coelution``), which rejects in-source fragments of other peptides.
3. **Mobility**    each fragment's 1/K0 centre in A's and in B's window (or one/two
   populations in a shared window) -> ``differs`` / ``same`` / ``not observed`` /
   ``not co-eluting``, with CCS from Mason-Schamp.
4. **Site**        site-containing fragments differ and site-free ones do not ->
   "supports"; the reverse -> "contradicts"; else "inconclusive". Every ladder segment
   is scored by how many fragment verdicts it is consistent with.

Evidence, not proof: a mobility difference of a fragment shows that the fragment carries
a structural difference, not which one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..core.ccs import ccs_from_inv_k0
from .peaks import MobilityConfig, RtPeakConfig, detect_mobility_populations, detect_rt_peaks
from .traces import TraceConfig, isotope_windows, species_chromatogram


@dataclass(frozen=True)
class CidConfig:
    ppm: float = 20.0
    fragment_isotopes: int = 2
    max_rt_shift: float = 2.0             # minutes between the DDA and the CID run
    rt_delta_tolerance: float = 0.3       # minutes: |ΔRT(CID) - ΔRT(DDA)| of the pair
    # Species windows are apex - k x left half-width .. apex + k x right half-width (not
    # valley to valley, which would reach into the partner's peak); co-elution is judged
    # over a wider k.
    window_half_widths: float = 2.0
    coelution_half_widths: float = 3.0
    max_changed: int = 12
    min_coelution: float = 0.8
    min_fragment_intensity: float = 100.0
    min_rel_mobility_diff: float = 0.008  # |Δ1/K0| / mean to call a fragment "differs"
    max_free_differ_fraction: float = 0.25
    rt: RtPeakConfig = field(default_factory=RtPeakConfig)
    mobility: MobilityConfig = field(default_factory=MobilityConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def _window(p, k: float) -> list[float]:
    return [p.apex_rt - k * p.half_width_left, p.apex_rt + k * p.half_width_right, p.apex_rt,
            p.half_width_left, p.half_width_right]


def map_species(rt: np.ndarray, y: np.ndarray, row: dict, cfg: CidConfig) -> dict | None:
    """Windows of species A and B in the CID run, from the trace ``(rt, y)``."""
    a, b = row["species_a"], row["species_b"]
    lo = min(a["rt_start"], b["rt_start"]) - cfg.max_rt_shift
    hi = max(a["rt_end"], b["rt_end"]) + cfg.max_rt_shift
    keep = (rt >= lo) & (rt <= hi)
    peaks = [p for p in detect_rt_peaks(rt[keep], y[keep], cfg.rt) if p.kind == "peak"]
    if not peaks:
        return None
    d_dda = b["rt_apex"] - a["rt_apex"]
    if abs(d_dda) <= cfg.rt_delta_tolerance:                    # IM-only (or coeluting) pair
        p = min(peaks, key=lambda p: abs(p.apex_rt - (a["rt_apex"] + b["rt_apex"]) / 2))
        offset = p.apex_rt - (a["rt_apex"] + b["rt_apex"]) / 2
        if abs(offset) > cfg.max_rt_shift:
            return None
        w = _window(p, cfg.window_half_widths)
        return {"shared": True, "offset": float(offset), "a": w, "b": w}
    best = None
    for pa in peaks:
        for pb in peaks:
            if pa is pb:
                continue
            miss = abs((pb.apex_rt - pa.apex_rt) - d_dda)
            offset = pa.apex_rt - a["rt_apex"]
            if miss > cfg.rt_delta_tolerance or abs(offset) > cfg.max_rt_shift:
                continue
            score = miss + 0.1 * abs(offset)
            if best is None or score < best[0]:
                best = (score, pa, pb, offset)
    if best is None:
        return None
    _, pa, pb, offset = best
    return {"shared": False, "offset": float(offset),
            "a": _window(pa, cfg.window_half_widths), "b": _window(pb, cfg.window_half_widths)}


def _fragments_to_test(msms: dict, cfg: CidConfig) -> list[dict]:
    loc = msms.get("localization") or {}
    if loc.get("fragments") and loc.get("best_segment") is not None:
        out, seen = [], set()
        changes = msms.get("fragment_changes") or []
        for f in loc["fragments"]:
            if f["index"] in seen:
                continue
            seen.add(f["index"])
            ch = changes[f["index"]] if f["index"] < len(changes) else {}
            out.append({"mz": f["mz"], "charge": ch.get("charge") or 1, "series": f["series"],
                        "label": f.get("label"), "prefix": f["prefix"],
                        "contains_site": bool(f.get("contains_best")),
                        "changed_in_dda": bool(f.get("changed")),
                        "rel": (ch.get("rel_a", 0) + ch.get("rel_b", 0)) / 2})
        return out
    changes = msms.get("fragment_changes") or []
    changed = sorted((c for c in changes if c["changed"]),
                     key=lambda c: -(c["rel_a"] + c["rel_b"]))[:cfg.max_changed]
    controls = sorted((c for c in changes if not c["changed"]),
                      key=lambda c: -(c["rel_a"] + c["rel_b"]))[:max(len(changed), 3)]
    return [{"mz": c["mz"], "charge": c.get("charge") or 1, "series": None, "label": None,
             "prefix": None, "contains_site": c in changed, "changed_in_dda": c in changed,
             "rel": (c["rel_a"] + c["rel_b"]) / 2} for c in changed + controls]


def _centre(x: np.ndarray, y: np.ndarray, cfg: CidConfig):
    """(centre, analysis) of a fragment mobilogram: the dominant population's centre."""
    if len(x) == 0 or y.sum() <= 0:
        return float("nan"), None
    ana = detect_mobility_populations(x, y, cfg.mobility)
    if ana.n_populations:
        main = max(ana.populations, key=lambda p: p.fraction)
        return main.centre, ana
    top = y >= 0.5 * y.max()
    return float(np.sum(x[top] * y[top]) / np.sum(y[top])), ana


def _mobilogram(pts: pd.DataFrame, window) -> tuple[np.ndarray, np.ndarray, float]:
    sel = pts[(pts["retention_time"] >= window[0]) & (pts["retention_time"] <= window[1])]
    sel = sel[np.isfinite(sel["mobility"])]
    if sel.empty:
        return np.array([]), np.array([]), 0.0
    g = sel.groupby("mobility")["intensity"].sum()
    return g.index.to_numpy(float), g.to_numpy(float), float(sel["intensity"].sum())


def confirm_candidate(cache, entry, row: dict, msms: dict, cfg: CidConfig = CidConfig(),
                      dataset_id: str | None = None) -> dict:
    """CID-TIMS evidence for one candidate (see module docstring)."""
    out = {"dataset_id": dataset_id, "rt_map": None, "fragments": [], "verdict": "not assessed",
           "summary": "", "segment_agreement": [], "notes": []}
    if row.get("species_b") is None:
        out["notes"].append("single species: nothing to compare")
        return out
    if not entry.mobility.get("present"):
        out["notes"].append("the CID-TIMS run has no ion mobility")
        return out
    frags = _fragments_to_test(msms, cfg)
    if not frags:
        out["notes"].append("no DDA fragments to test (no MS/MS comparison for this pair)")
        return out
    tcfg = TraceConfig(ppm=cfg.ppm, n_isotopes=2)
    rt, y = species_chromatogram(cache, entry, row["mono_mz"], row["charge"], tcfg)
    mapping = map_species(rt, y, row, cfg)
    method = "precursor"
    windows = [isotope_windows(f["mz"], f["charge"], cfg.fragment_isotopes, cfg.ppm)
               for f in frags]
    pts = cache.load_mz_window(entry, [w for ws in windows for w in ws],
                               columns=("mz", "intensity", "mobility", "frame"))
    axis = rt
    per_frag = []
    for ws in windows:
        m = np.zeros(len(pts), dtype=bool)
        mz = pts["mz"].to_numpy(float)
        for lo, hi in ws:
            m |= (mz >= lo) & (mz <= hi)
        per_frag.append(pts[m])
    xics = [p.groupby("retention_time")["intensity"].sum().reindex(axis, fill_value=0.0)
            .to_numpy(float) for p in per_frag]
    reference = y
    if mapping is None and xics:
        top = np.argsort([-f["rel"] for f in frags])[:5]
        reference = np.sum([xics[k] for k in top], axis=0)
        mapping = map_species(axis, reference, row, cfg)
        method = "fragments"
    if mapping is None:
        out["notes"].append("species not found in the CID-TIMS run (no precursor or fragment "
                            f"trace within ±{cfg.max_rt_shift:g} min matching the pair's ΔRT)")
        out["verdict"] = "not found"
        return out
    mapping["method"] = method
    out["rt_map"] = mapping
    # Co-elution is judged per species, around its apex: a fragment of this peptide
    # follows the precursor's peak shape there; an interference elutes differently.
    spans = []
    k = cfg.coelution_half_widths
    for key in ("a", "b") if not mapping["shared"] else ("a",):
        apex, hl, hr = mapping[key][2], mapping[key][3], mapping[key][4]
        spans.append((key, (axis >= apex - k * hl) & (axis <= apex + k * hr)))
    for f, p, xic in zip(frags, per_frag, xics):
        rec = dict(f)
        rec.pop("rel", None)
        xa, ya, ta = _mobilogram(p, mapping["a"])
        xb, yb, tb = _mobilogram(p, mapping["b"])
        totals = {"a": ta, "b": tb}
        cos = [_cosine(xic[m], reference[m]) for key, m in spans
               if totals[key] >= cfg.min_fragment_intensity]
        rec["coelution"] = min(cos) if cos else float("nan")
        rec.update(mobility_a=None, mobility_b=None, delta_mobility=None, rel_diff_pct=None,
                   ccs_a=None, ccs_b=None, delta_ccs=None, n_populations=None)
        if max(ta, tb) < cfg.min_fragment_intensity:
            rec["verdict"] = "not observed"
        elif not np.isfinite(rec["coelution"]) or rec["coelution"] < cfg.min_coelution:
            rec["verdict"] = "not co-eluting"
        elif mapping["shared"]:
            centre, ana = _centre(xa, ya, cfg)
            n = ana.n_populations if ana else 0
            rec["n_populations"] = n
            if n == 2:
                c1, c2 = sorted(p_.centre for p_ in ana.populations)
                rec.update(mobility_a=c1, mobility_b=c2, delta_mobility=c2 - c1,
                           rel_diff_pct=ana.relative_difference_pct, verdict="differs")
            else:
                rec.update(mobility_a=centre, mobility_b=centre, delta_mobility=0.0,
                           rel_diff_pct=0.0, verdict="same" if n == 1 else "not observed")
        else:
            ca, _ = _centre(xa, ya, cfg)
            cb, _ = _centre(xb, yb, cfg)
            if not (np.isfinite(ca) and np.isfinite(cb)) or min(ta, tb) < cfg.min_fragment_intensity:
                rec["verdict"] = "not observed"
            else:
                rel = (cb - ca) / ((ca + cb) / 2)
                rec.update(mobility_a=ca, mobility_b=cb, delta_mobility=cb - ca,
                           rel_diff_pct=100 * rel,
                           verdict="differs" if abs(rel) >= cfg.min_rel_mobility_diff
                           else "same")
        if rec["mobility_a"] is not None and np.isfinite(rec["mobility_a"]):
            z = int(rec["charge"] or 1)
            rec["ccs_a"] = float(ccs_from_inv_k0(rec["mobility_a"], rec["mz"], z))
            rec["ccs_b"] = float(ccs_from_inv_k0(rec["mobility_b"], rec["mz"], z))
            rec["delta_ccs"] = rec["ccs_b"] - rec["ccs_a"]
        out["fragments"].append(rec)
    _judge(out, msms, cfg)
    return out


def _judge(out: dict, msms: dict, cfg: CidConfig) -> None:
    obs = [f for f in out["fragments"] if f["verdict"] in ("differs", "same")]
    cont = [f for f in obs if f["contains_site"]]
    free = [f for f in obs if not f["contains_site"]]
    c_diff = sum(f["verdict"] == "differs" for f in cont)
    f_diff = sum(f["verdict"] == "differs" for f in free)
    differing = sorted({round(f["mz"], 4) for f in obs if f["verdict"] == "differs"})
    if not obs:
        out["verdict"] = "inconclusive"
        out["summary"] = "no tested fragment observed and co-eluting in the CID-TIMS run"
    elif c_diff and free and f_diff <= cfg.max_free_differ_fraction * len(free):
        out["verdict"] = "supports"
        out["summary"] = (f"{c_diff}/{len(cont)} site-containing fragments differ in 1/K0, "
                          f"{len(free) - f_diff}/{len(free)} site-free fragments do not")
    elif f_diff > c_diff:
        out["verdict"] = "contradicts"
        out["summary"] = (f"{f_diff}/{len(free)} predicted site-free fragments differ in 1/K0 "
                          f"but only {c_diff}/{len(cont)} site-containing ones")
    else:
        out["verdict"] = "inconclusive"
        out["summary"] = (f"{c_diff}/{len(cont)} site-containing and {f_diff}/{len(free)} "
                          "site-free fragments differ in 1/K0")
    out["differing_fragments"] = differing
    loc = msms.get("localization") or {}
    segs = loc.get("segments") or []
    if not segs or not any(f.get("prefix") is not None for f in obs):
        return
    agreement = []
    for k, s in enumerate(segs):
        if s["kind"] not in ("residue", "pair", "gap"):
            continue
        n_ok = 0
        for f in obs:
            if f.get("prefix") is None:
                continue
            contains = (f["prefix"] >= s["end"] - 0.02 if f["series"] == "b"
                        else f["prefix"] <= s["start"] + 0.02)
            n_ok += contains == (f["verdict"] == "differs")
        agreement.append({"segment": k, "label": s["label"], "consistent": n_ok,
                          "of": sum(1 for f in obs if f.get("prefix") is not None)})
    top = max(a["consistent"] for a in agreement) if agreement else 0
    for a in agreement:
        a["best"] = a["consistent"] == top
    out["segment_agreement"] = agreement
    best = loc.get("best_segment")
    if out["verdict"] == "supports" and best is not None and not any(
            a["best"] and a["segment"] == best for a in agreement):
        out["notes"].append("fragment mobilities fit another segment better than the "
                            "DDA-localised site")


def confirm_records(cache, entry, records: list[dict], cfg: CidConfig = CidConfig(),
                    dataset_id: str | None = None) -> list[dict]:
    """Add ``cid_tims`` to every candidate record (dicts as saved in candidates.json)."""
    for r in records:
        msms = r.get("msms") or {}
        if r.get("status") == "excluded":
            r["cid_tims"] = {"verdict": "not assessed", "notes": ["excluded candidate"],
                             "dataset_id": dataset_id, "fragments": []}
            continue
        r["cid_tims"] = confirm_candidate(cache, entry, r, msms, cfg, dataset_id)
        v = r["cid_tims"]["verdict"]
        flag = None
        if v == "supports":
            flag = f"CID-TIMS supports the site: {r['cid_tims']['summary']}"
        elif v == "contradicts":
            flag = f"CID-TIMS contradicts the site: {r['cid_tims']['summary']}"
        if flag:
            r["flags"] = [f for f in r.get("flags", []) if not f.startswith("CID-TIMS")] + [flag]
    return records


def fragment_mobilograms(cache, entry, cid: dict, cfg: CidConfig = CidConfig()) -> list[dict]:
    """Mobilograms of each tested fragment in species A's and B's CID-TIMS windows."""
    mapping = cid.get("rt_map")
    frags = cid.get("fragments") or []
    if not mapping or not frags:
        return []
    windows = [isotope_windows(f["mz"], f.get("charge") or 1, cfg.fragment_isotopes, cfg.ppm)
               for f in frags]
    pts = cache.load_mz_window(entry, [w for ws in windows for w in ws],
                               columns=("mz", "intensity", "mobility", "frame"))
    mz = pts["mz"].to_numpy(float)
    out = []
    for f, ws in zip(frags, windows):
        m = np.zeros(len(pts), dtype=bool)
        for lo, hi in ws:
            m |= (mz >= lo) & (mz <= hi)
        sub = pts[m]
        rec = {"mz": f["mz"]}
        for key in ("a", "b"):
            x, y, _ = _mobilogram(sub, mapping[key])
            rec[key] = {"x": x.tolist(), "y": y.tolist()}
        out.append(rec)
    return out
