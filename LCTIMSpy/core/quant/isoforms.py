"""Sequence-first isomer search: a typed peptide, its Asn/Asp family, and every peak.

Starting from a peptide sequence (no identification needed):

* ``isoform_family``   the sequence and, optionally, its Asn/Asp family -- each N
                       deamidated to D/isoD (+0.984 Da), each N or D cyclised to the
                       succinimide (-17.027 / -18.011 Da). Forms of one mass are one
                       isomer group (positional deamidations of a two-N peptide share
                       a mass); each form keeps its candidate site.
* ``find_group_peaks`` every chromatographic peak of a group, split into its mobility
                       populations, in each chosen run and charge; observations are
                       merged across runs, and the peaks of the most abundant charge
                       define the group's molecules (P1, P2, ... in RT order).
* ``build_groups``     the chosen peaks as project groups (one molecule per peak, with
                       its expected RT and 1/K0) and the peaks of every peak set.

Isomers of one mass are told apart here only by where they elute and drift; which peak
is Asp and which isoAsp cannot be said from MS alone without standards. All putative.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .. import chem
from ..project.model import (
    MAX_SLOTS,
    IsomerGroup,
    Molecule,
    Peak,
    make_precursor,
    new_id,
    peakset_key,
)

DEAMIDATION = chem.lookup_mod("Deamidated")      # N -> D, +0.984016
SUCCINIMIDE = chem.lookup_mod("Succinimide")      # D -> succinimide, -18.010565
# Asn -> succinimide (-NH3) gives the same residue as Asp -> succinimide (-H2O); written
# as D[Succinimide] at the site, its mass relative to the native N is -17.026549.
_CHARGE = re.compile(r"^(?:z=)?(\d+(?:,\d+)*)\+*$|^(\d)\+{1,}$", re.I)


class IsoformError(ValueError):
    """A sequence line that cannot be read."""


@dataclass
class IsoformConfig:
    ppm: float = 10.0
    n_isotopes: int = 2
    min_snr: float = 5.0
    min_rel_area: float = 0.02          # of the group's largest peak, to be kept by default
    max_peaks: int = 6                  # per group (kept by default; the rest listed)
    rt_merge: float = 0.15              # min: one peak across runs if apexes are this close
    im_merge_rel: float = 0.006         # relative 1/K0 for one population across runs
    include_family: bool = True
    mobility: dict = field(default_factory=dict)    # discovery MobilityConfig overrides
    rt: dict = field(default_factory=dict)          # discovery RtPeakConfig overrides

    def with_overrides(self, o: dict | None) -> IsoformConfig:
        if not o:
            return self
        known = {k: v for k, v in o.items() if k in self.__dataclass_fields__ and v is not None}
        return replace(self, **known)


# ---- the family ---------------------------------------------------------------------------

@dataclass
class Form:
    kind: str                     # "native" | "deamidated" | "succinimide"
    sequence: str                 # notation for core.chem.parse_peptide
    position: int | None = None   # 1-based residue of the modification site
    residue: str | None = None    # the residue it started as (N or D)
    label: str = ""


@dataclass
class FormGroup:
    key: str                      # "native" | "deamidated" | "succinimide-N" | "succinimide-D"
    label: str
    kind: str
    delta: float                  # Da from the typed sequence
    neutral_mass: float
    forms: list[Form]
    mz: dict[int, float] = field(default_factory=dict)

    @property
    def sites(self) -> list[int]:
        return [f.position for f in self.forms if f.position is not None]


def parse_sequence_line(line: str, default_charges: list[int]) -> tuple[str, list[int]]:
    """``"VYPNGAGVK 2+ 3+"`` -> (sequence, [2, 3]); the sequence is validated."""
    words = line.split()
    if not words:
        raise IsoformError("empty line")
    charges: list[int] = []
    rest = []
    for w in words[1:]:
        m = _CHARGE.match(w)
        if m:
            charges += [int(c) for c in (m.group(1) or m.group(2)).split(",")]
        else:
            rest.append(w)
    if rest:
        raise IsoformError(f"cannot read {' '.join(rest)!r}: give a sequence and its charges (2+ 3+)")
    try:
        chem.parse_peptide(words[0])
    except chem.UnknownModification as exc:
        raise IsoformError(str(exc)) from exc
    return words[0], sorted(set(charges or default_charges))


def _with_site(p: chem.Peptide, position: int, residue: str, mod: chem.ModDef | None) -> str:
    res = p.residues[:position - 1] + residue + p.residues[position:]
    mods = list(p.mods)
    if mod is not None:
        mods.append(chem.Mod(position, mod.delta, mod.name, mod.composition, mod.isomer))
    return chem.Peptide(res, tuple(sorted(mods, key=lambda m: m.position))).display()


def isoform_family(sequence: str, include_family: bool = True,
                   charges: list[int] | None = None) -> list[FormGroup]:
    """The typed form and (optionally) its single-event Asn/Asp relatives, one group per mass.

    Residues that already carry a modification are not sites.
    """
    p = chem.parse_peptide(sequence)
    native_mass = p.neutral_mass
    groups = [FormGroup("native", "native (as typed)", "native", 0.0, native_mass,
                        [Form("native", p.display(), label="as typed")])]
    if include_family:
        modified = {m.position for m in p.mods}
        n_sites = [i + 1 for i, r in enumerate(p.residues) if r == "N" and i + 1 not in modified]
        d_sites = [i + 1 for i, r in enumerate(p.residues) if r == "D" and i + 1 not in modified]
        if n_sites:
            forms = [Form("deamidated", _with_site(p, i, "D", None), i, "N",
                          f"N{i}→D/isoD{_motif(p.residues, i)}") for i in n_sites]
            groups.append(FormGroup("deamidated", "deamidated (+0.984 Da)", "deamidated",
                                    DEAMIDATION.delta, native_mass + DEAMIDATION.delta, forms))
            forms = [Form("succinimide", _with_site(p, i, "D", SUCCINIMIDE), i, "N",
                          f"N{i} succinimide") for i in n_sites]
            delta = SUCCINIMIDE.delta + DEAMIDATION.delta
            groups.append(FormGroup("succinimide-N", "succinimide from Asn (−17.027 Da)",
                                    "succinimide", delta, native_mass + delta, forms))
        if d_sites:
            forms = [Form("succinimide", _with_site(p, i, "D", SUCCINIMIDE), i, "D",
                          f"D{i} succinimide") for i in d_sites]
            groups.append(FormGroup("succinimide-D", "succinimide from Asp (−18.011 Da)",
                                    "succinimide", SUCCINIMIDE.delta,
                                    native_mass + SUCCINIMIDE.delta, forms))
    for g in groups:
        g.mz = {z: chem.precursor_mz(g.neutral_mass, z) for z in (charges or [])}
    return groups


def _motif(residues: str, position: int) -> str:
    """Asn followed by G or S deamidates fastest: say so in the label."""
    nxt = residues[position] if position < len(residues) else ""
    return f" (N{nxt} motif)" if nxt in ("G", "S") else ""


# ---- peaks --------------------------------------------------------------------------------

@dataclass
class Observation:
    """One RT peak (or one mobility population inside it) in one run at one charge."""
    replicate: str                # dataset id
    charge: int
    rt_apex: float
    rt_start: float
    rt_end: float
    fwhm: float
    area: float
    snr: float
    im: float | None = None
    im_fwhm: float | None = None
    im_lo: float | None = None    # box when the RT peak holds two mobility populations
    im_hi: float | None = None
    peak: str | None = None       # the group peak it belongs to


def _trace_config(cfg: IsoformConfig):
    from ...discovery.peaks import MobilityConfig, RtPeakConfig
    from ...discovery.traces import TraceConfig

    rt = RtPeakConfig(**{k: v for k, v in {"min_snr": cfg.min_snr, **cfg.rt}.items()
                         if k in RtPeakConfig.__dataclass_fields__})
    mob = MobilityConfig(**{k: v for k, v in cfg.mobility.items()
                            if k in MobilityConfig.__dataclass_fields__})
    return TraceConfig(ppm=cfg.ppm, n_isotopes=cfg.n_isotopes, rt=rt, mobility=mob)


def observe(cache, entry, replicate: str, mono_mz: float, charge: int,
            cfg: IsoformConfig) -> list[Observation]:
    """Every RT peak of the species in one run, split into its mobility populations."""
    from ...discovery.traces import analyze_species

    sa = analyze_species(cache, entry, mono_mz, charge, _trace_config(cfg))
    out = []
    for p, mob in zip(sa.rt_peaks, sa.mobility):
        if p.kind != "peak" or p.snr < cfg.min_snr:
            continue
        base = Observation(replicate, charge, p.apex_rt, p.start_rt, p.end_rt, p.fwhm,
                           p.area, p.snr)
        pops = mob.populations if mob is not None else []
        if mob is not None and mob.n_populations == 2 and len(pops) == 2:
            lo, hi = sorted(pops, key=lambda q: q.centre)
            mid = (lo.centre * hi.fwhm + hi.centre * lo.fwhm) / (lo.fwhm + hi.fwhm)
            for q, box in ((lo, (lo.centre - 2 * lo.fwhm, mid)), (hi, (mid, hi.centre + 2 * hi.fwhm))):
                out.append(replace(base, area=p.area * q.fraction, im=q.centre, im_fwhm=q.fwhm,
                                   im_lo=round(box[0], 4), im_hi=round(box[1], 4)))
        elif pops:
            out.append(replace(base, im=pops[0].centre, im_fwhm=pops[0].fwhm))
        else:
            out.append(base)
    return out


@dataclass
class _Cluster:
    obs: list[Observation]

    @property
    def rt(self) -> float:
        return float(np.median([o.rt_apex for o in self.obs]))

    @property
    def im(self) -> float | None:
        v = [o.im for o in self.obs if o.im is not None]
        return float(np.median(v)) if v else None

    @property
    def area(self) -> float:
        return float(sum(o.area for o in self.obs))

    @property
    def split(self) -> bool:
        return any(o.im_lo is not None for o in self.obs)

    def accepts(self, o: Observation, cfg: IsoformConfig) -> bool:
        if any(x.replicate == o.replicate for x in self.obs):
            return False
        if abs(o.rt_apex - self.rt) > cfg.rt_merge:
            return False
        im = self.im
        if im is None or o.im is None:
            return True
        # Unsplit observations carry the centre of the whole RT peak: they merge with
        # either population only when the other runs did not split it.
        if self.split != (o.im_lo is not None):
            return not self.split and o.im_lo is None
        return abs(o.im - im) / im <= cfg.im_merge_rel


def merge_observations(obs: list[Observation], cfg: IsoformConfig) -> list[_Cluster]:
    clusters: list[_Cluster] = []
    for o in sorted(obs, key=lambda o: -o.area):
        best = None
        for c in clusters:
            if c.accepts(o, cfg) and (best is None or abs(c.rt - o.rt_apex) < abs(best.rt - o.rt_apex)):
                best = c
        if best is None:
            clusters.append(_Cluster([o]))
        else:
            best.obs.append(o)
    return clusters


def find_group_peaks(cache, runs: list[tuple[str, object]], group: FormGroup,
                     charges: list[int], cfg: IsoformConfig) -> dict:
    """The group's peaks across runs and charges.

    ``runs``: (dataset id, cache entry). The charge with the most signal defines the
    peaks (one molecule each); the other charges' peaks are matched to them by RT,
    then by mobility order among peaks co-eluting within ``rt_merge``.
    """
    by_charge: dict[int, list[_Cluster]] = {}
    all_obs: list[Observation] = []
    for z in charges:
        mono = chem.precursor_mz(group.neutral_mass, z)
        obs = []
        for ds, entry in runs:
            obs += observe(cache, entry, ds, mono, z, cfg)
        all_obs += obs
        by_charge[z] = merge_observations(obs, cfg)
    totals = {z: sum(c.area for c in cl) for z, cl in by_charge.items()}
    flags = []
    if not any(totals.values()):
        return {"primary_charge": None, "peaks": [], "observations": [], "flags":
                [f"no peak above S/N {cfg.min_snr:g} at any charge"]}
    primary = max(totals, key=lambda z: totals[z])
    main = sorted(by_charge[primary], key=lambda c: (c.rt, c.im or 0.0))
    top = max(c.area for c in main)
    ranked = sorted(main, key=lambda c: -c.area)
    kept_ids = {id(c) for c in ranked[:cfg.max_peaks] if c.area >= cfg.min_rel_area * top}
    if len(main) > cfg.max_peaks:
        flags.append(f"{len(main)} peaks found; the {cfg.max_peaks} largest are kept by default")
    peaks = []
    for i, c in enumerate(main):
        pid = f"P{i + 1}"
        for o in c.obs:
            o.peak = pid
        peaks.append({"id": pid, "rt": round(c.rt, 4), "im": None if c.im is None else round(c.im, 5),
                      "im_by_charge": {primary: c.im}, "area": c.area, "rel_area": c.area / top,
                      "snr": float(max(o.snr for o in c.obs)), "n_runs": len(c.obs),
                      "mobility_split": c.split, "charges": [primary],
                      "kept": id(c) in kept_ids})
    for z, clusters in by_charge.items():
        if z == primary:
            continue
        _match_charge(clusters, main, peaks, z, cfg)
    return {"primary_charge": primary, "peaks": peaks,
            "observations": [asdict(o) for o in all_obs], "flags": flags}


def _match_charge(clusters: list[_Cluster], main: list[_Cluster], peaks: list[dict], z: int,
                  cfg: IsoformConfig) -> None:
    """Give another charge's clusters the id of the primary peak they elute with."""
    free = list(range(len(main)))
    for c in sorted(clusters, key=lambda c: -c.area):
        near = [i for i in free if abs(main[i].rt - c.rt) <= cfg.rt_merge]
        if not near:
            continue
        if len(near) > 1 and c.im is not None:
            # Co-eluting peaks: the same mobility order at every charge.
            same_rt = sorted(near, key=lambda i: main[i].im or 0.0)
            mine = sorted((x for x in clusters if abs(x.rt - c.rt) <= cfg.rt_merge),
                          key=lambda x: x.im or 0.0)
            rank = min(mine.index(c), len(same_rt) - 1)
            i = same_rt[rank]
        else:
            i = min(near, key=lambda i: abs(main[i].rt - c.rt))
        free.remove(i)
        for o in c.obs:
            o.peak = peaks[i]["id"]
        peaks[i]["charges"].append(z)
        peaks[i]["im_by_charge"][z] = c.im


# ---- into the project ---------------------------------------------------------------------

def build_groups(name: str, groups: list[dict], replicates: dict[str, str],
                 n_isotopes: int = 3) -> tuple[list[dict], dict[str, list[dict]], dict]:
    """Project groups for the kept peaks, and the peaks of every peak set.

    ``groups``: preview groups (``FormGroup`` fields plus ``peaks``, ``observations`` and
    ``charges``), each peak with ``kept``. ``replicates``: dataset id -> replicate id.
    Returns (group dicts to insert, {peak set key: [peak dicts]},
    {group id: {preview peak id: molecule id}}).
    """
    out, peaksets, provenance = [], {}, {}
    for g in groups:
        kept = [p for p in g.get("peaks", []) if p.get("kept")]
        if not kept:
            continue
        form = g["forms"][0]
        grp = IsomerGroup(new_id("g"), f"{name} · {g['label']}",
                          origin={"sequence": name, "key": g["key"], "kind": g["kind"],
                                  "delta": g["delta"], "forms": g["forms"]})
        ids = {}
        for slot, p in enumerate(kept):
            ims = {int(z): v for z, v in (p.get("im_by_charge") or {}).items()}
            m = Molecule(new_id("m"), "peptide", f"{name} {g['key']} {p['id']}",
                         sequence=form["sequence"], isomer_label=p["id"],
                         expected_rt=round(float(p["rt"]), 4),
                         slot=slot if slot < MAX_SLOTS else None)
            for z in g["charges"]:
                prec = make_precursor(m, int(z), n_isotopes=n_isotopes)
                if ims.get(int(z)) is not None:
                    prec.expected_im = round(float(ims[int(z)]), 5)
                m.precursors.append(prec)
            grp.molecules.append(m)
            ids[p["id"]] = m
        for o in g.get("observations", []):
            m = ids.get(o.get("peak"))
            rid = replicates.get(o["replicate"])
            if m is None or rid is None:
                continue
            prec = next(q for q in m.precursors if q.charge == int(o["charge"]))
            key = peakset_key(grp.id, prec.adduct_key, rid)
            peaksets.setdefault(key, []).append(asdict(Peak(
                new_id("k"), round(o["rt_start"], 4), round(o["rt_end"], 4), m.id,
                im_start=o.get("im_lo"), im_end=o.get("im_hi"), source="auto")))
        for key, peaks in peaksets.items():
            if key.startswith(grp.id + "|"):
                peaks.sort(key=lambda k: (k["rt_start"], k["im_start"] or 0.0))
        provenance[grp.id] = {p["id"]: ids[p["id"]].id for p in kept}
        out.append(asdict(grp))
    return out, peaksets, provenance


def preview(cache, runs: list[tuple[str, object]], lines: list[str], default_charges: list[int],
            cfg: IsoformConfig, reporter=None) -> dict:
    """Forms, m/z and peaks for each typed sequence (nothing is written)."""
    from ..progress import ProgressEvent

    parsed = []
    for line in (raw.strip() for raw in lines):
        if not line or line.startswith("#"):
            continue
        try:
            seq, charges = parse_sequence_line(line, default_charges)
            parsed.append((line, seq, charges, None))
        except IsoformError as exc:
            parsed.append((line, None, [], str(exc)))
    total = sum(len(isoform_family(s, cfg.include_family)) for _, s, _, e in parsed if s)
    done = 0
    out = []
    for line, seq, charges, error in parsed:
        item = {"input": line, "sequence": seq, "charges": charges, "error": error, "groups": []}
        if seq:
            for g in isoform_family(seq, cfg.include_family, charges):
                if reporter:
                    reporter(ProgressEvent("isoforms", done, total, f"{seq}: {g.label}"))
                found = find_group_peaks(cache, runs, g, charges, cfg)
                item["groups"].append({**asdict(g), "charges": charges, **found})
                done += 1
        out.append(item)
    if reporter:
        reporter(ProgressEvent("isoforms", total, total, "done"))
    return {"sequences": out, "runs": [ds for ds, _ in runs], "settings": asdict(cfg)}
