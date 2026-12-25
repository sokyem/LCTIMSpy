"""MS/MS of a group's isomeric peaks: similarity, the isomerized residue, the deamidation site.

For one isomer group of the project (typically added by ``core.quant.isoforms``):

* **spectra per peak**  the DDA-PASEF spectra assigned to each picked peak
  (``target_spectra``) in every run, at the charge with the most clean spectra;
  ambiguous ones are listed, not used.
* **similarity**        cosine / spectral angle between the peaks' best spectra, and the
  spread between a peak's own spectra (two isomers are only "different in MS/MS" when
  their cosine falls below that spread).
* **isomer site**       each peak against a reference peak: per-fragment changes
  (``discovery.localize``), placed on the *known* sequence's b/y ladder
  (``discovery.denovo.sequence_ladder``) and turned into a site posterior
  (``localize_site``).
* **mass-shift site**   for deamidated / succinimide forms with more than one candidate
  residue: the site-determining b/y ions of each candidate (those whose m/z differs
  between candidates), scored per spectrum with a binomial probability (Ascore-like).

Everything is putative; Asp vs isoAsp at a site is not named without standards.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from .. import chem
from ..project.model import IsomerGroup, Project, Replicate, peakset_key
from .msms import target_spectra

SITES_VERSION = 1


@dataclass
class SiteConfig:
    precursor_ppm: float = 15.0
    precursor_isotopes: int = 2
    rt_margin: float = 0.02
    fragment_ppm: float = 20.0
    fragment_da_floor: float = 0.005
    mode: str = "auto"                     # auto | isoasp | epimer | any
    reference: str | None = None           # molecule id; None = the most intense peak
    max_spectra: int = 12                  # per peak, most intense first
    peak_depth: int = 10                   # Ascore-like: peaks kept per 100 m/z
    min_peaks: int = 10                    # spectra with fewer peaks are "poor"

    def with_overrides(self, o: dict | None) -> SiteConfig:
        if not o:
            return self
        return replace(self, **{k: v for k, v in o.items() if k in self.__dataclass_fields__})


# ---- fingerprint ---------------------------------------------------------------------------

def group_hash(project: Project, group: IsomerGroup, entry_keys: dict[str, str | None],
               cfg: SiteConfig, cid_keys: dict[str, str | None] | None = None) -> str:
    """Every input of a group's site result: peaks, sequences, runs (and their CID-TIMS
    runs), settings."""
    keys = sorted(k for k in project.peaksets if k.startswith(group.id + "|"))
    doc = {
        "v": SITES_VERSION,
        "molecules": [[m.id, m.sequence, [[p.id, p.charge, round(p.mz, 7)] for p in m.precursors]]
                      for m in group.molecules],
        "peaks": {k: [[p.molecule_id, p.rt_start, p.rt_end, p.im_start, p.im_end, p.excluded]
                      for p in project.peaksets[k]] for k in keys},
        "runs": [[r.id, entry_keys.get(r.id), r.excluded, (cid_keys or {}).get(r.id)]
                 for r in project.replicates],
        "origin": group.origin, "cfg": asdict(cfg),
    }
    return hashlib.sha1(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---- spectra --------------------------------------------------------------------------------

def _msms_cfg(cfg: SiteConfig):
    from ...discovery.msms import MsmsConfig

    return MsmsConfig(precursor_ppm=cfg.precursor_ppm, fragment_ppm=cfg.fragment_ppm,
                      fragment_da_floor=cfg.fragment_da_floor, min_peaks=cfg.min_peaks)


def _loc_cfg(cfg: SiteConfig):
    from ...discovery.localize import LocalizeConfig

    return LocalizeConfig(fragment_ppm=cfg.fragment_ppm, fragment_da_floor=cfg.fragment_da_floor)


def peak_spectra(project: Project, group: IsomerGroup, runs: list[tuple[Replicate, object]],
                 cache, cfg: SiteConfig) -> dict:
    """The spectra of each peak, at the charge with the most clean spectra.

    Returns ``{charge, precursor_mz, spectra: [info], raw: {(replicate id, spectrum id):
    (mz, intensity)}}``; ``info`` carries ``molecule_id``, ``ambiguous``, ``reasons``,
    ``n_peaks`` and ``used``.
    """
    live = [(r, e) for r, e in runs if not r.excluded and e is not None]
    best = None
    for prec in (group.molecules[0].precursors if group.molecules else []):
        spectra = target_spectra(project, group, prec, live, cache, cfg.precursor_ppm,
                                 cfg.precursor_isotopes, cfg.rt_margin)
        clean = sum(1 for s in spectra if not s["ambiguous"])
        if best is None or clean > best[0]:
            best = (clean, prec, spectra)
    if best is None:
        return {"charge": None, "precursor_mz": None, "spectra": [], "raw": {}}
    _, prec, spectra = best
    _soften_reach(group, prec.charge, spectra)
    raw = {}
    for rep, entry in live:
        ids = [s["spectrum_id"] for s in spectra if s["replicate_id"] == rep.id]
        for sid, arrays in (cache.load_msms(entry, ids) if ids else {}).items():
            raw[(rep.id, int(sid))] = arrays
    for s in spectra:
        mz, _ = raw.get((s["replicate_id"], s["spectrum_id"]), (np.array([]), np.array([])))
        s["n_peaks"] = int(len(mz))
        if s["n_peaks"] < cfg.min_peaks:
            s["ambiguous"] = True
            s["reasons"] = [*s["reasons"], f"poor MS/MS: {s['n_peaks']} peaks"]
    # Per peak, the most intense clean spectra are used.
    for mid in {s["molecule_id"] for s in spectra if s["molecule_id"]}:
        mine = sorted((s for s in spectra if s["molecule_id"] == mid and not s["ambiguous"]),
                      key=lambda s: -(s["intensity"] if math.isfinite(s["intensity"]) else 0))
        for s in mine[:cfg.max_spectra]:
            s["used"] = True
    for s in spectra:
        s.setdefault("used", False)
    return {"charge": prec.charge, "precursor_mz": prec.mz, "precursor_id": prec.id,
            "spectra": spectra, "raw": raw}


_REACH = "isolation 1/K0 range reaches "


def _soften_reach(group: IsomerGroup, charge: int, spectra: list[dict]) -> None:
    """A spectrum whose 1/K0 isolation range only touches a neighbour's box is kept.

    ``target_spectra`` flags any overlap of the isolation range with another isomer's
    1/K0 box. For co-eluting populations a few % apart that rejects every spectrum,
    although the neighbour's ions sit mostly outside the range. As in discovery, the
    spectrum is ambiguous only when the range contains the neighbour's centre (its
    expected 1/K0); otherwise the overlap is noted and the spectrum used.
    """
    centre = {}
    for m in group.molecules:
        p = next((q for q in m.precursors if q.charge == charge), None)
        centre[m.isomer_label or m.name] = p.expected_im if p else None
    for s in spectra:
        reasons = []
        for r in s["reasons"]:
            if not r.startswith(_REACH):
                reasons.append(r)
                continue
            lo, hi = s["isolation_mobility_low"], s["isolation_mobility_high"]
            names = r[len(_REACH):].split(", ")
            inside = [n for n in names if centre.get(n) is None
                      or not (math.isfinite(lo) and math.isfinite(hi))
                      or lo <= centre[n] <= hi]
            if inside:
                reasons.append(_REACH + ", ".join(inside) + " (its 1/K0 centre)")
            else:
                s.setdefault("notes", []).append(
                    f"isolation range touches the 1/K0 box of {', '.join(names)}, not its centre")
        s["reasons"] = reasons
        s["ambiguous"] = bool(reasons)


def _pools(sp: dict, cfg: SiteConfig) -> dict[str, dict]:
    """Per molecule: preprocessed spectra (similarity) and fragment-normalised ones."""
    from ...discovery.localize import normalise_spectrum
    from ...discovery.msms import preprocess

    mcfg, lcfg = _msms_cfg(cfg), _loc_cfg(cfg)
    out: dict[str, dict] = {}
    for s in sp["spectra"]:
        if not s["used"]:
            continue
        mz, it = sp["raw"][(s["replicate_id"], s["spectrum_id"])]
        iso_mz = s["isolation_mz"] if math.isfinite(s["isolation_mz"]) else None
        iso_w = s["isolation_width"] if math.isfinite(s["isolation_width"]) else None
        p = out.setdefault(s["molecule_id"], {"pre": [], "norm": [], "raw": [], "info": []})
        p["pre"].append(preprocess(mz, it, mcfg, iso_mz, iso_w))
        p["norm"].append(normalise_spectrum(mz, it, lcfg, iso_mz, iso_w))
        p["raw"].append((mz, it, iso_mz, iso_w))
        p["info"].append(s)
    return out


# ---- similarity -----------------------------------------------------------------------------

def similarity_matrix(group: IsomerGroup, pools: dict[str, dict], cfg: SiteConfig,
                      n_max: int = 6) -> dict:
    """Cosines between peaks against the spread of each peak's own spectra.

    Per pair: the best spectra's cosine and spectral angle, the median of all
    cross-peak cosines, and a one-sided Mann-Whitney test that cross-peak cosines are
    lower than within-peak ones (``distinct`` at p < 0.05). Needs >= 2 spectra on a side.
    """
    from scipy import stats

    from ...discovery.msms import similarity

    mcfg = _msms_cfg(cfg)
    within, within_all = {}, {}
    for m in group.molecules:
        pre = pools.get(m.id, {}).get("pre", [])[:n_max]
        cos = [similarity(pre[a], pre[b], mcfg)["cosine"] for a in range(len(pre))
               for b in range(a + 1, len(pre))]
        within_all[m.id] = [c for c in cos if math.isfinite(c)]
        within[m.id] = float(np.median(within_all[m.id])) if within_all[m.id] else None
    pairs = []
    ids = [m.id for m in group.molecules if pools.get(m.id)]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            s = similarity(pools[a]["pre"][0], pools[b]["pre"][0], mcfg)
            cross = [similarity(x, y, mcfg)["cosine"] for x in pools[a]["pre"][:n_max]
                     for y in pools[b]["pre"][:n_max]]
            cross = [c for c in cross if math.isfinite(c)]
            ref = within_all[a] + within_all[b]
            p = None
            if len(cross) >= 2 and len(ref) >= 1:
                p = float(stats.mannwhitneyu(cross, ref, alternative="less").pvalue)
            pairs.append({"a": a, "b": b, "cosine": s["cosine"], "spectral_angle": s["spectral_angle"],
                          "n_matched": s["n_matched"],
                          "cross_median": float(np.median(cross)) if cross else None,
                          "n_cross": len(cross), "n_within": len(ref), "p": p,
                          "distinct": None if p is None else bool(p < 0.05)})
    return {"within": within, "pairs": pairs}


# ---- the isomer site ------------------------------------------------------------------------

def choose_mode(requested: str, group: IsomerGroup, sequence: str,
                family_seen: bool) -> tuple[str, str]:
    if requested != "auto":
        return requested, "set by the user"
    kind = (group.origin or {}).get("kind")
    if kind in ("deamidated", "succinimide"):
        return "isoasp", f"{kind} form: the site residue is Asp/isoAsp"
    residues = chem.parse_peptide(sequence).residues
    if family_seen and "D" in residues:
        return "isoasp", "Asn/Asp family observed and the sequence has Asp"
    return "epimer", "no Asn/Asp family for this sequence: any chiral residue"


def isomer_site(sequence: str, neutral_mass: float, ref_pool: list, other_pool: list,
                mode: str, cfg: SiteConfig, noise=None) -> dict:
    """``other`` against ``ref``: fragment changes and the site posterior on the known sequence."""
    from ...discovery.denovo import DenovoConfig, localize_site, sequence_ladder
    from ...discovery.localize import consensus_fragments, fragment_changes

    lcfg = _loc_cfg(cfg)
    changes, summary = fragment_changes(consensus_fragments(ref_pool, other_pool, lcfg), lcfg, noise)
    p = chem.parse_peptide(sequence)
    dcfg = DenovoConfig(fragment_ppm=cfg.fragment_ppm, fragment_da_floor=cfg.fragment_da_floor)
    ladder = sequence_ladder(p.residues, p.canonical_mods, changes, neutral_mass, dcfg)
    loc = localize_site(ladder, changes, mode, dcfg)
    loc["ladder"] = {"sequence": p.display(), "source": "typed sequence", "coverage": 1.0,
                     "complementary_fraction": None, "tags": []}
    loc["denovo"] = None
    return {"fragment_changes": changes, "fragment_summary": summary, "localization": loc}


# ---- the mass-shift site --------------------------------------------------------------------

def _tol(mz: float, cfg: SiteConfig) -> float:
    return max(mz * cfg.fragment_ppm * 1e-6, cfg.fragment_da_floor)


def _filtered(mz, it, depth: int, iso_mz=None, iso_w=None):
    """Top ``depth`` peaks per 100 m/z (the precursor region removed)."""
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    if iso_mz is not None and iso_w:
        keep = np.abs(mz - iso_mz) > iso_w / 2
        mz, it = mz[keep], it[keep]
    keep = np.zeros(len(mz), bool)
    for w in np.unique(np.floor(mz / 100)):
        idx = np.flatnonzero(np.floor(mz / 100) == w)
        keep[idx[np.argsort(it[idx])[-depth:]]] = True
    return mz[keep], it[keep]


def site_determining(candidates: list[dict], charge: int) -> list[list[dict]]:
    """Per candidate, its b/y ions whose m/z no other candidate shares (1+ .. min(z, 2)+)."""
    ions = []
    for c in candidates:
        pep = chem.parse_peptide(c["sequence"])
        ions.append(chem.fragment_ions(pep, ("b", "y"), tuple(range(1, min(charge, 2) + 1))))
    out = []
    for i, mine in enumerate(ions):
        others = [x.mz for j, other in enumerate(ions) if j != i for x in other]
        others = np.sort(np.array(others)) if others else np.array([])
        keep = []
        for ion in mine:
            near = others[np.searchsorted(others, ion.mz - 0.02):np.searchsorted(others, ion.mz + 0.02)] \
                if len(others) else []
            if not len(near):
                keep.append({"label": ion.label, "mz": ion.mz, "ion_type": ion.ion_type,
                             "ordinal": ion.ordinal, "charge": ion.charge})
        out.append(keep)
    return out


def shift_site(candidates: list[dict], spectra: list[tuple], charge: int, cfg: SiteConfig) -> dict:
    """Which candidate residue carries the mass shift, from the site-determining ions.

    ``candidates``: ``[{position, sequence, label}]``; ``spectra``: (mz, intensity,
    isolation m/z, isolation width). Per spectrum and candidate, the binomial
    probability of matching k of the candidate's n site-determining ions by chance
    (``p`` from the peak density at ``peak_depth`` per 100 m/z) gives a score
    -log10(P); the posterior per spectrum is proportional to 10^score, and spectra are
    combined by summing scores. One candidate: reported as such, nothing to decide.
    """
    from scipy import stats

    out = {"candidates": [], "best": None, "posterior": None, "spectra_agree": None,
           "n_spectra": len(spectra), "notes": []}
    if len(candidates) < 2:
        if candidates:
            out["best"] = candidates[0]["position"]
            out["notes"].append("one candidate residue: the site follows from the mass")
        out["candidates"] = [{**c, "n_ions": 0, "matched": [], "score": None, "posterior": 1.0}
                             for c in candidates]
        return out
    sd = site_determining(candidates, charge)
    totals = np.zeros(len(candidates))
    matched_all = [dict() for _ in candidates]
    votes = np.zeros(len(candidates), int)
    for mz, it, iso_mz, iso_w in spectra:
        fmz, fit = _filtered(mz, it, cfg.peak_depth, iso_mz, iso_w)
        if len(fmz) == 0:
            continue
        # Chance of a random peak within tolerance of a given m/z.
        p = min(0.5, cfg.peak_depth * 2 * _tol(float(np.median(fmz)), cfg) / 100.0)
        scores = np.zeros(len(candidates))
        for i, ions in enumerate(sd):
            k = 0
            for ion in ions:
                d = np.abs(fmz - ion["mz"])
                j = int(np.argmin(d))
                if d[j] <= _tol(ion["mz"], cfg):
                    k += 1
                    rel = float(fit[j] / fit.max())
                    matched_all[i][ion["label"]] = max(matched_all[i].get(ion["label"], 0.0), rel)
            n = len(ions)
            scores[i] = -math.log10(max(stats.binom.sf(k - 1, n, p), 1e-300)) if n and k else 0.0
        totals += scores
        if scores.max() > 0 and (scores == scores.max()).sum() == 1:
            votes[int(np.argmax(scores))] += 1
    post = 10 ** (totals - totals.max())
    post /= post.sum()
    best = int(np.argmax(post))
    for i, c in enumerate(candidates):
        out["candidates"].append({**c, "n_ions": len(sd[i]), "score": float(totals[i]),
                                  "posterior": float(post[i]),
                                  "matched": [{"label": lab, "rel": v}
                                              for lab, v in sorted(matched_all[i].items())]})
    out["best"] = candidates[best]["position"]
    out["posterior"] = float(post[best])
    out["spectra_agree"] = int(votes[best])
    if totals.max() == 0:
        out["best"], out["posterior"] = None, None
        out["notes"].append("no site-determining ion observed: the site cannot be told")
    return out


# ---- one group --------------------------------------------------------------------------------

def compare_group(project: Project, group: IsomerGroup, runs: list[tuple[Replicate, object]],
                  cache, cfg: SiteConfig, family_seen: bool = False,
                  cid_runs: dict[str, tuple[str, object]] | None = None) -> dict:
    """MS/MS similarity, mass-shift site and isomer site for one group (see module doc);
    with ``cid_runs`` ({DDA replicate id: (CID dataset id, CID cache entry)}) each
    comparison is also checked with fragment mobilities (``confirm_cid``)."""
    from ...discovery.localize import NoiseModel

    origin = group.origin or {}
    labels = {m.id: (m.isomer_label or m.name) for m in group.molecules}
    out = {"group_id": group.id, "label": group.label, "origin": origin, "charge": None,
           "peaks": [], "spectra": [], "similarity": None, "shift_site": {}, "comparisons": [],
           "reference": None, "mode": None, "mode_reason": None, "notes": []}
    sp = peak_spectra(project, group, runs, cache, cfg)
    out["charge"], out["precursor_mz"] = sp["charge"], sp["precursor_mz"]
    out["spectra"] = [{k: v for k, v in s.items()} for s in sp["spectra"]]
    pools = _pools(sp, cfg)
    for m in group.molecules:
        mine = [s for s in sp["spectra"] if s["molecule_id"] == m.id]
        used = [s for s in mine if s["used"]]
        best = used[0] if used else None
        out["peaks"].append({"molecule_id": m.id, "label": labels[m.id], "sequence": m.sequence,
                             "n_spectra": len(mine), "n_used": len(used),
                             "intensity": float(sum(s["intensity"] for s in used
                                                    if math.isfinite(s["intensity"]))),
                             "best": {"replicate_id": best["replicate_id"],
                                      "spectrum_id": best["spectrum_id"]} if best else None})
    if not pools:
        out["notes"].append("no clean MS/MS spectrum in any peak: nothing to compare")
        return out
    out["similarity"] = similarity_matrix(group, pools, cfg)

    # Mass-shift site (deamidated / succinimide forms): per peak, which residue.
    forms = origin.get("forms") or []
    candidates = [{"position": f["position"], "sequence": f["sequence"], "label": f["label"]}
                  for f in forms if f.get("position") is not None]
    site_seq = {}
    for m in group.molecules:
        if candidates and pools.get(m.id):
            res = shift_site(candidates, pools[m.id]["raw"], sp["charge"], cfg)
            out["shift_site"][m.id] = res
            hit = next((c for c in candidates if c["position"] == res["best"]), None)
            if hit:
                site_seq[m.id] = hit["sequence"]

    # Isomer site: every peak against the reference.
    with_spectra = [p for p in out["peaks"] if pools.get(p["molecule_id"])]
    if len(with_spectra) < 2:
        out["notes"].append("fewer than two peaks with clean MS/MS: no isomer comparison")
        return out
    ref = cfg.reference if cfg.reference in pools else max(with_spectra, key=lambda p: p["intensity"])["molecule_id"]
    out["reference"] = ref
    seq0 = site_seq.get(ref) or next(m.sequence for m in group.molecules if m.id == ref)
    mode, reason = choose_mode(cfg.mode, group, seq0, family_seen)
    out["mode"], out["mode_reason"] = mode, reason
    noise = NoiseModel.fit([p["norm"] for p in pools.values()], _loc_cfg(cfg))
    mass = chem.parse_peptide(seq0).neutral_mass
    for p in with_spectra:
        mid = p["molecule_id"]
        if mid == ref:
            continue
        seq = site_seq.get(mid) or seq0
        if seq != seq0:
            out["notes"].append(f"{labels[mid]} and {labels[ref]} carry the shift at different "
                                "residues: compared on the reference's sequence")
        res = isomer_site(seq0, mass, pools[ref]["norm"], pools[mid]["norm"], mode, cfg, noise)
        res["fragment_summary"]["noise_model"] = noise.to_dict()
        out["comparisons"].append({"reference": ref, "other": mid, **res})
    if cid_runs:
        dda = {r.id: e for r, e in runs}
        for c in out["comparisons"]:
            c["cid_tims"] = confirm_cid(project, group, out["charge"], c, dda, cid_runs, cache)
    return out


# ---- CID-TIMS --------------------------------------------------------------------------------

def _species(project: Project, group: IsomerGroup, charge: int, molecule_id: str,
             replicate_id: str, dda_entry, cache) -> dict | None:
    """The ``species`` dict of discovery for one picked peak: bounds and the apex of the
    DDA trace inside them."""
    from ...discovery.traces import TraceConfig, species_chromatogram

    m = next(x for x in group.molecules if x.id == molecule_id)
    prec = next((p for p in m.precursors if p.charge == charge), None)
    if prec is None:
        return None
    peaks = [k for k in project.peaksets.get(peakset_key(group.id, prec.adduct_key, replicate_id), [])
             if k.molecule_id == molecule_id and not k.excluded]
    if not peaks:
        return None
    k = peaks[0]
    apex = (k.rt_start + k.rt_end) / 2
    if dda_entry is not None:
        rt, y = species_chromatogram(cache, dda_entry, prec.mz, charge, TraceConfig(n_isotopes=2))
        sel = (rt >= k.rt_start) & (rt <= k.rt_end)
        if sel.any() and y[sel].max() > 0:
            apex = float(rt[sel][int(np.argmax(y[sel]))])
    im = (k.im_start + k.im_end) / 2 if k.im_start is not None and k.im_end is not None \
        else (prec.expected_im if prec.expected_im is not None else float("nan"))
    return {"rt_start": k.rt_start, "rt_end": k.rt_end, "rt_apex": apex, "mobility": im,
            "mz": prec.mz}


def confirm_cid(project: Project, group: IsomerGroup, charge: int, comparison: dict,
                dda: dict[str, object], cid_runs: dict[str, tuple[str, object]], cache) -> list[dict]:
    """``discovery.cid_confirm`` for one comparison, once per CID-TIMS run.

    The pair's RT windows come from its picked peaks in the DDA run paired with that
    CID-TIMS run (the first such run when several share one); the fragments tested are
    the comparison's ladder fragments (site-containing or not).

    m/z windows use the project's MS1 tolerance, not discovery's 20 ppm: a deamidated
    form's monoisotopic peak (+0.984 Da) lies ~18 ppm (2+) from the native M+1 isotope
    (+1.003 Da), so a wide window merges the family's traces and can map a co-eluting
    pair onto the deamidated form's peak.
    """
    from ...discovery.cid_confirm import CidConfig, confirm_candidate, fragment_mobilograms

    s = project.settings
    mz = next((p.mz for m in group.molecules for p in m.precursors if p.charge == charge), None)
    ppm = s.tolerance_value if s.tolerance_unit == "ppm" or not mz else s.tolerance_value / mz * 1e6
    cfg = CidConfig(ppm=float(min(ppm, 20.0)))
    out, done = [], set()
    for rid, (cid_ds, cid_entry) in cid_runs.items():
        if cid_ds in done or cid_entry is None:
            continue
        a = _species(project, group, charge, comparison["reference"], rid, dda.get(rid), cache)
        b = _species(project, group, charge, comparison["other"], rid, dda.get(rid), cache)
        if a is None or b is None:
            continue
        done.add(cid_ds)
        row = {"mono_mz": a["mz"], "charge": charge, "species_a": a, "species_b": b}
        res = confirm_candidate(cache, cid_entry, row, comparison, cfg, cid_ds)
        res["replicate_id"] = rid
        res["mobilograms"] = fragment_mobilograms(cache, cid_entry, res, cfg)
        out.append(res)
    return out


def family_seen(project: Project, group: IsomerGroup) -> bool:
    """Another group of the same typed sequence is a deamidated or succinimide form."""
    seq = (group.origin or {}).get("sequence")
    return bool(seq) and any((g.origin or {}).get("sequence") == seq
                             and (g.origin or {}).get("kind") in ("deamidated", "succinimide")
                             for g in project.groups if g.id != group.id)
