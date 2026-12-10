"""Synthetic LC-TIMS-MS runs with known ground truth, for testing and validation.

A scenario is a list of ``Species``: a neutral monoisotopic mass observed at
one charge state, eluting as a Gaussian in RT and drifting as a Gaussian in
1/K0, with an averagine-like isotope envelope. Two species with the same mass
and different RT and/or mobility model a putative isomer pair; a different
sequence of the same mass, an Na+ adduct, a second charge state, or a coeluting
pair can be added the same way.

These runs test the *software* -- detection limits, grouping, classification
logic. They are not evidence about real isomers, and must never be reported as
such (spec §15).
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Re-exported: discovery modules import these from here.
from ..core.chem import NEUTRON, PROTON  # noqa: F401
from ..core.isotopes import averagine_pattern  # noqa: F401


@dataclass(frozen=True)
class Species:
    name: str
    neutral_mass: float
    charge: int
    rt: float                      # apex, minutes
    mobility: float                # apex, 1/K0
    abundance: float = 1e5         # apex intensity of the most abundant isotope
    rt_sigma: float = 0.04         # minutes
    mobility_sigma: float = 0.006  # 1/K0
    n_isotopes: int = 4
    sequence: str | None = None    # ground-truth identity, if any
    mods: str = ""                 # canonical mods ("pos:+delta;..."), for fragment masses
    # 0 = fragment intensities identical to any species of the same sequence;
    # > 0 perturbs them (isomer-specific fragmentation), deterministically.
    msms_variant: float = 0.0
    # Ground truth for site localisation: the 1-based residue whose isomerization
    # changes fragmentation. Only fragments containing it (b_k, k >= site; y_j,
    # j >= n - site + 1) are scaled, by exp(+/-site_effect) with a fixed sign each.
    site: int | None = None
    site_effect: float = 0.0
    # Relative isotope intensities; None = averagine. A different pattern at the
    # same nominal mass models an isobaric species of another composition.
    isotope_pattern: tuple[float, ...] | None = None

    @property
    def mono_mz(self) -> float:
        return self.neutral_mass / self.charge + PROTON

    def pattern(self) -> np.ndarray:
        if self.isotope_pattern is not None:
            p = np.asarray(self.isotope_pattern, dtype=float)[: self.n_isotopes]
            return p / p.max()
        return averagine_pattern(self.neutral_mass, self.n_isotopes)


@dataclass
class Scenario:
    species: list[Species]
    n_frames: int = 300
    seconds_per_frame: float = 1.2
    msms_every: int = 0             # every n-th frame is MS/MS (0 = MS1 only)
    mobility_range: tuple[float, float] = (0.6, 1.6)
    scan_step: float = 0.001        # 1/K0 per TIMS scan
    mz_jitter_ppm: float = 2.0
    noise_points: int = 150         # random background points per frame
    noise_level: float = 30.0
    min_signal: float = 5.0         # points below this are not recorded
    seed: int = 0
    # DDA-PASEF: in each MS/MS frame the top-N eluting species above a minimum
    # intensity are selected from the preceding MS1 frame.
    msms_top_n: int = 4
    msms_min_intensity: float = 2000.0
    isolation_width: float = 2.0    # m/z
    isolation_scans: int = 15       # half-width of the TIMS scan range (scans)
    # What the MS/MS frames are: "dda" (DDA-PASEF, above), "dia" (diaPASEF) or
    # "prm" (prm-PASEF). dia and prm acquire ``ms2_windows`` -- (isolation m/z,
    # isolation width, 1/K0 low, 1/K0 high) -- each in its own scan range: dia
    # frames cycle through window groups of ``dia_group_size`` consecutive
    # windows; every prm frame acquires every window (one per target).
    ms2_mode: str = "dda"
    ms2_windows: tuple[tuple[float, float, float, float], ...] = ()
    dia_group_size: int = 2
    fragment_scale: float = 0.2     # fragment intensity per unit of isolated precursor
    # In-source CID before TIMS ("CID-TIMS"): a share of each species with a sequence
    # fragments in the source; its b/y ions appear in the MS1 frames with their *own*
    # 1/K0 (``fragment_mobility``). For a species with a ``site``, fragments containing
    # the site are shifted by ``site_mobility_shift`` -- the ground truth CID-TIMS tests.
    in_source_cid: bool = False
    cid_yield: float = 0.3
    site_mobility_shift: float = 0.03
    notes: list[str] = field(default_factory=list)

    def rt_of(self, frame: int) -> float:
        return frame * self.seconds_per_frame / 60.0

    def is_ms1(self, frame: int) -> bool:
        return not self.msms_every or frame % self.msms_every != 0

    def msms_type(self, frame: int) -> int:
        """Bruker's MsMsType of the frame: 0 MS1, 8 DDA-PASEF, 9 diaPASEF, 10 prm-PASEF."""
        return 0 if self.is_ms1(frame) else {"dda": 8, "dia": 9, "prm": 10}[self.ms2_mode]

    def scan_of(self, mobility: float) -> int:
        return int(round((self.mobility_range[1] - mobility) / self.scan_step))

    def dia_groups(self) -> list[list[int]]:
        n = max(1, self.dia_group_size)
        idx = list(range(len(self.ms2_windows)))
        return [idx[i:i + n] for i in range(0, len(idx), n)]

    def ms2_frame_windows(self, frame: int) -> list[int]:
        """The ``ms2_windows`` a dia / prm frame acquires (none for MS1 or DDA frames)."""
        if self.is_ms1(frame) or self.ms2_mode not in ("dia", "prm") or not self.ms2_windows:
            return []
        if self.ms2_mode == "prm":
            return list(range(len(self.ms2_windows)))
        groups = self.dia_groups()
        return groups[(frame // self.msms_every - 1) % len(groups)]


def _crc(text: str) -> int:
    import zlib

    return zlib.crc32(text.encode())


def site_containing(sequence: str, site: int) -> np.ndarray:
    """Per ``fragment_ladder`` ion (b1..b(n-1), y1..y(n-1)): 1 if it contains residue ``site``."""
    n = len(sequence)
    k = np.arange(1, n)
    return np.concatenate([k >= site, k >= n - site + 1]).astype(float)


def fragment_mobility(sp: Species, frag_mz: np.ndarray, site_shift: float) -> np.ndarray:
    """1/K0 of a species' singly charged in-source fragments (a smooth function of m/z),
    shifted by ``site_shift`` for fragments containing the species' ``site``."""
    mob = 0.55 + 0.00045 * np.asarray(frag_mz, dtype=float)
    if sp.sequence and sp.site:
        mob = mob + site_shift * site_containing(sp.sequence, sp.site)
    return mob


def fragment_pattern(sp: Species) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic fragment m/z and relative intensities for one species.

    Species of the same sequence share the pattern exactly unless
    ``msms_variant`` perturbs it; species without a sequence get unrelated
    fragments.
    """
    if sp.sequence:
        from .fragments import fragment_ladder

        mz, _ = fragment_ladder(sp.sequence, sp.mods)
        rel = np.random.default_rng(_crc(sp.sequence)).uniform(0.05, 1.0, len(mz))
    else:
        rng = np.random.default_rng(_crc(sp.name))
        mz = np.sort(rng.uniform(150, min(1500, sp.neutral_mass), 25))
        rel = rng.uniform(0.05, 1.0, len(mz))
    if sp.msms_variant:
        rel = rel * np.exp(sp.msms_variant *
                           np.random.default_rng(_crc(sp.name + "variant")).normal(0, 1, len(rel)))
    if sp.sequence and sp.site and sp.site_effect:
        rel = rel * np.exp(sp.site_effect * site_containing(sp.sequence, sp.site)
                           * np.random.default_rng(_crc(sp.sequence + "site")).choice([-1, 1], len(rel)))
    return mz, rel / rel.max()


def _elution(sp: Species, rt: float) -> float:
    return math.exp(-0.5 * ((rt - sp.rt) / sp.rt_sigma) ** 2)


def isolated_fraction(sp: Species, isolation_mz: float, width: float) -> float:
    """Summed relative intensity of the species' isotopes inside an isolation window."""
    return float(sum(rel for k, rel in enumerate(sp.pattern())
                     if abs(sp.mono_mz + k * NEUTRON / sp.charge - isolation_mz) <= width / 2))


def pasef_plan(s: Scenario):
    """(precursor rows, PASEF rows, contributions) for the scenario's DDA-PASEF frames.

    ``contributions[pid]`` lists ``(species index, weight)`` for every species
    whose isotopes fall inside the isolation window and scan range: the MS/MS
    spectrum is their intensity-weighted sum, so co-isolation is modelled.
    """
    lo, hi = s.mobility_range
    precursors, pasef, contributions = [], [], {}
    pid = 0
    if not s.msms_every or s.ms2_mode != "dda":
        return precursors, pasef, contributions
    for f in range(1, s.n_frames + 1):
        if s.is_ms1(f) or f == 1:
            continue
        parent = f - 1
        rt = s.rt_of(parent)
        current = [(sp.abundance * _elution(sp, rt), i) for i, sp in enumerate(s.species)]
        chosen = [i for inten, i in sorted(current, reverse=True)[:s.msms_top_n]
                  if inten >= s.msms_min_intensity]
        for i in chosen:
            sp = s.species[i]
            pattern = sp.pattern()
            k_top = int(np.argmax(pattern))
            largest = sp.mono_mz + k_top * NEUTRON / sp.charge
            scan = (hi - sp.mobility) / s.scan_step
            pid += 1
            precursors.append((pid, largest, largest, sp.mono_mz, sp.charge, scan,
                               current[i][0], parent))
            begin, end = int(scan) - s.isolation_scans, int(scan) + s.isolation_scans
            pasef.append((f, begin, end, largest, s.isolation_width, 30.0, pid))
            mob_lo, mob_hi = hi - s.scan_step * end, hi - s.scan_step * begin
            contrib = []
            for j, other in enumerate(s.species):
                inten = other.abundance * _elution(other, rt)
                if inten < s.min_signal:
                    continue
                iso = other.pattern()
                in_window = sum(rel for k, rel in enumerate(iso)
                                if abs(other.mono_mz + k * NEUTRON / other.charge - largest)
                                <= s.isolation_width / 2)
                z_lo = (mob_lo - other.mobility) / (other.mobility_sigma * math.sqrt(2))
                z_hi = (mob_hi - other.mobility) / (other.mobility_sigma * math.sqrt(2))
                in_scans = 0.5 * (math.erf(z_hi) - math.erf(z_lo))
                weight = inten * in_window * in_scans
                if weight > 0:
                    contrib.append((j, weight))
            contributions[pid] = contrib
    return precursors, pasef, contributions


class SyntheticFrameSource:
    """A FrameSource producing the scenario's MS1 points (and a linear TIMS calibration)."""

    def __init__(self, scenario: Scenario):
        self.s = scenario
        lo, hi = scenario.mobility_range
        self._grid = np.arange(lo, hi, scenario.scan_step)        # one value per TIMS scan

    def read_frame(self, frame_id: int, num_scans: int):
        s = self.s
        rng = np.random.default_rng([s.seed, frame_id])
        rt = s.rt_of(frame_id)
        if s.ms2_frame_windows(frame_id):
            return self._ms2_frame(frame_id, rng)
        mz_parts, int_parts, mob_parts = [], [], []
        for sp in s.species:
            elution = math.exp(-0.5 * ((rt - sp.rt) / sp.rt_sigma) ** 2)
            if elution * sp.abundance < s.min_signal:
                continue
            drift = np.exp(-0.5 * ((self._grid - sp.mobility) / sp.mobility_sigma) ** 2)
            scans = self._grid[drift * elution * sp.abundance >= s.min_signal]
            weights = np.exp(-0.5 * ((scans - sp.mobility) / sp.mobility_sigma) ** 2)
            pattern = sp.pattern()
            survive = 1 - s.cid_yield if s.in_source_cid and sp.sequence else 1.0
            for k, rel in enumerate(pattern):
                inten = sp.abundance * elution * survive * rel * weights
                keep = inten >= s.min_signal
                if not keep.any():
                    continue
                n = int(keep.sum())
                mz = sp.mono_mz + k * NEUTRON / sp.charge
                jitter = rng.normal(0, s.mz_jitter_ppm * 1e-6 * mz, n)
                mz_parts.append(mz + jitter)
                int_parts.append(np.round(inten[keep] * rng.uniform(0.85, 1.15, n)))
                mob_parts.append(scans[keep])
            if s.in_source_cid and sp.sequence:
                frag_mz, rel = fragment_pattern(sp)
                mob = fragment_mobility(sp, frag_mz, s.site_mobility_shift)
                level = sp.abundance * elution * s.cid_yield
                drift = np.exp(-0.5 * ((self._grid[None, :] - mob[:, None])
                                       / sp.mobility_sigma) ** 2)
                inten = level * rel[:, None] * drift
                keep = inten >= s.min_signal
                if keep.any():
                    fi, si = np.nonzero(keep)
                    mz = frag_mz[fi]
                    mz_parts.append(mz + rng.normal(0, s.mz_jitter_ppm * 1e-6 * mz))
                    int_parts.append(np.round(inten[fi, si] * rng.uniform(0.85, 1.15, len(fi))))
                    mob_parts.append(self._grid[si])
        if s.noise_points:
            mz_parts.append(rng.uniform(100, 1700, s.noise_points))
            int_parts.append(np.round(rng.exponential(s.noise_level, s.noise_points)) + 1)
            mob_parts.append(rng.choice(self._grid, s.noise_points))
        mz = np.concatenate(mz_parts)
        order = np.argsort(mz)
        return mz[order], np.concatenate(int_parts)[order], np.concatenate(mob_parts)[order]

    def _ms2_frame(self, frame_id: int, rng):
        """A dia / prm frame: each species' fragments at its own 1/K0, in every window
        that isolates (some of) its isotopes, plus background in each window."""
        s = self.s
        rt = s.rt_of(frame_id)
        mz_parts, int_parts, mob_parts = [], [], []
        for w in s.ms2_frame_windows(frame_id):
            iso_mz, width, mob_lo, mob_hi = s.ms2_windows[w]
            grid = self._grid[(self._grid >= mob_lo) & (self._grid <= mob_hi)]
            for sp in s.species:
                isolated = isolated_fraction(sp, iso_mz, width)
                level = sp.abundance * _elution(sp, rt) * isolated * s.fragment_scale
                if level < s.min_signal * 0.01:
                    continue
                drift = np.exp(-0.5 * ((grid - sp.mobility) / sp.mobility_sigma) ** 2)
                frag_mz, rel = fragment_pattern(sp)
                inten = level * rel[:, None] * drift[None, :]
                keep = inten >= s.min_signal
                if not keep.any():
                    continue
                fi, si = np.nonzero(keep)
                mz = frag_mz[fi]
                mz_parts.append(mz + rng.normal(0, s.mz_jitter_ppm * 1e-6 * mz))
                int_parts.append(np.round(inten[fi, si] * rng.uniform(0.85, 1.15, len(fi))))
                mob_parts.append(grid[si])
            if s.noise_points and len(grid):
                n = s.noise_points // 3
                mz_parts.append(rng.uniform(100, 1700, n))
                int_parts.append(np.round(rng.exponential(s.noise_level, n)) + 1)
                mob_parts.append(rng.choice(grid, n))
        if not mz_parts:
            return None
        mz = np.concatenate(mz_parts)
        order = np.argsort(mz)
        return mz[order], np.concatenate(int_parts)[order], np.concatenate(mob_parts)[order]

    def scan_to_mobility(self, frame_id: int, scans):
        lo, hi = self.s.mobility_range
        return hi - self.s.scan_step * np.asarray(scans, dtype=float)

    def read_pasef_msms(self, precursor_ids):
        if not hasattr(self, "_contrib"):
            self._contrib = pasef_plan(self.s)[2]
        out = {}
        for pid in precursor_ids:
            parts_mz, parts_int = [], []
            for j, weight in self._contrib.get(int(pid), []):
                mz, rel = fragment_pattern(self.s.species[j])
                parts_mz.append(mz)
                parts_int.append(rel * weight * 0.2)
            rng = np.random.default_rng([self.s.seed, int(pid), 7])
            parts_mz.append(rng.uniform(100, 1500, 15))                      # chemical noise
            parts_int.append(rng.uniform(0.005, 0.03, 15) * max(
                (w for _, w in self._contrib.get(int(pid), [])), default=1000.0) * 0.2)
            mz = np.concatenate(parts_mz)
            inten = np.concatenate(parts_int) * rng.uniform(0.85, 1.15, len(mz))
            order = np.argsort(mz)
            out[int(pid)] = (mz[order], inten[order])
        return out


def write_synthetic_d(root: Path, name: str, scenario: Scenario) -> Path:
    """A minimal ``.d`` folder whose Frames table matches the scenario."""
    d = Path(root) / name
    d.mkdir(parents=True)
    (d / "analysis.tdf_bin").write_bytes(b"\0" * 16)
    conn = sqlite3.connect(d / "analysis.tdf")
    conn.execute("CREATE TABLE Frames (Id INTEGER PRIMARY KEY, Time REAL, Polarity TEXT, "
                 "MsMsType INTEGER, NumScans INTEGER)")
    n_scans = int(round((scenario.mobility_range[1] - scenario.mobility_range[0])
                        / scenario.scan_step))
    conn.executemany("INSERT INTO Frames VALUES (?, ?, ?, ?, ?)", [
        (f, f * scenario.seconds_per_frame, "+", scenario.msms_type(f), n_scans)
        for f in range(1, scenario.n_frames + 1)])
    _write_ms2_tables(conn, scenario)
    precursors, pasef, _ = pasef_plan(scenario)
    if precursors:
        conn.execute("CREATE TABLE Precursors (Id INTEGER PRIMARY KEY, LargestPeakMz REAL, "
                     "AverageMz REAL, MonoisotopicMz REAL, Charge INTEGER, ScanNumber REAL, "
                     "Intensity REAL, Parent INTEGER)")
        conn.executemany("INSERT INTO Precursors VALUES (?, ?, ?, ?, ?, ?, ?, ?)", precursors)
        conn.execute("CREATE TABLE PasefFrameMsMsInfo (Frame INTEGER, ScanNumBegin INTEGER, "
                     "ScanNumEnd INTEGER, IsolationMz REAL, IsolationWidth REAL, "
                     "CollisionEnergy REAL, Precursor INTEGER)")
        conn.executemany("INSERT INTO PasefFrameMsMsInfo VALUES (?, ?, ?, ?, ?, ?, ?)", pasef)
    conn.execute("CREATE TABLE GlobalMetadata (Key TEXT PRIMARY KEY, Value TEXT)")
    conn.executemany("INSERT INTO GlobalMetadata VALUES (?, ?)", [
        ("MzAcqRangeLower", "100"), ("MzAcqRangeUpper", "1700"),
        ("OneOverK0AcqRangeLower", str(scenario.mobility_range[0])),
        ("OneOverK0AcqRangeUpper", str(scenario.mobility_range[1])),
        ("InstrumentName", "synthetic"), ("AcquisitionSoftware", "LCTIMSpy.discovery.synthetic")])
    conn.commit()
    conn.close()
    return d


def _write_ms2_tables(conn: sqlite3.Connection, s: Scenario) -> None:
    """Bruker's diaPASEF / prm-PASEF tables for the scenario's MS2 frames."""
    if s.ms2_mode not in ("dia", "prm") or not s.msms_every or not s.ms2_windows:
        return
    frames = [f for f in range(1, s.n_frames + 1) if s.ms2_frame_windows(f)]
    rows = [(s.scan_of(hi), s.scan_of(lo), mz, width, 25.0) for mz, width, lo, hi in s.ms2_windows]
    if s.ms2_mode == "dia":
        groups = s.dia_groups()
        conn.execute("CREATE TABLE DiaFrameMsMsWindowGroups (Id INTEGER PRIMARY KEY)")
        conn.executemany("INSERT INTO DiaFrameMsMsWindowGroups VALUES (?)", [(g + 1,) for g in range(len(groups))])
        conn.execute("CREATE TABLE DiaFrameMsMsWindows (WindowGroup INTEGER, ScanNumBegin INTEGER, "
                     "ScanNumEnd INTEGER, IsolationMz REAL, IsolationWidth REAL, CollisionEnergy REAL)")
        conn.executemany("INSERT INTO DiaFrameMsMsWindows VALUES (?, ?, ?, ?, ?, ?)",
                         [(g + 1, *rows[w]) for g, ws in enumerate(groups) for w in ws])
        conn.execute("CREATE TABLE DiaFrameMsMsInfo (Frame INTEGER PRIMARY KEY, WindowGroup INTEGER)")
        conn.executemany("INSERT INTO DiaFrameMsMsInfo VALUES (?, ?)", [
            (f, next(g + 1 for g, ws in enumerate(groups) if ws == s.ms2_frame_windows(f))) for f in frames])
    else:
        conn.execute("CREATE TABLE PrmTargets (Id INTEGER PRIMARY KEY, ExternalId TEXT, Time REAL, "
                     "OneOverK0 REAL, MonoisotopicMz REAL, Charge INTEGER, Description TEXT)")
        conn.executemany("INSERT INTO PrmTargets VALUES (?, ?, ?, ?, ?, ?, ?)", [
            (w + 1, f"T{w + 1}", None, (lo + hi) / 2, mz, None, f"target {w + 1}")
            for w, (mz, _, lo, hi) in enumerate(s.ms2_windows)])
        conn.execute("CREATE TABLE PrmFrameMsMsInfo (Frame INTEGER, ScanNumBegin INTEGER, ScanNumEnd INTEGER, "
                     "IsolationMz REAL, IsolationWidth REAL, CollisionEnergy REAL, Target INTEGER)")
        conn.executemany("INSERT INTO PrmFrameMsMsInfo VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [(f, *rows[w], w + 1) for f in frames for w in s.ms2_frame_windows(f)])


# ---- demo study v2: an isoAsp/Asp study in two conditions --------------------------------

@dataclass(frozen=True)
class DemoIsomer:
    sequence: str                  # project notation (isomer label in brackets)
    label: str                     # "Asp" | "isoAsp"
    rt: float                      # apex, minutes
    mobility: dict                 # charge -> 1/K0
    abundance: float               # apex intensity of the top isotope, 2+, control
    fold: float                    # abundance multiplier in the second condition


# Group 1 separates in RT (isoAsp elutes first); group 2 co-elutes and separates
# only in mobility, so it needs a 1/K0 box per isomer.
DEMO_GROUPS = (
    (DemoIsomer("VYPDGAGVK", "Asp", 2.10, {2: 0.780, 3: 0.650}, 2.0e5, 1.0),
     DemoIsomer("VYPD[isoAsp]GAGVK", "isoAsp", 1.85, {2: 0.771, 3: 0.644}, 1.0e5, 4.0)),
    (DemoIsomer("HLVDEPQNLIK", "Asp", 3.20, {2: 0.955, 3: 0.780}, 1.5e5, 1.0),
     DemoIsomer("HLVD[isoAsp]EPQNLIK", "isoAsp", 3.20, {2: 0.985, 3: 0.800}, 1.2e5, 0.5)),
)
DEMO_CHARGE_FRACTION = {2: 1.0, 3: 0.35}
DEMO_CONDITIONS = ("Control", "Stressed")
DEMO_REPLICATES = 3
DEMO_RT_SHIFTS = (0.0, 0.015, -0.010, 0.020, -0.015, 0.005)
DEMO_ABUNDANCE_CV = 0.06
DEMO_ISOTOPES = 4


@dataclass
class DemoRun:
    name: str
    condition: str
    d_path: Path
    scenario: Scenario


@dataclass
class DemoStudy:
    runs: list[DemoRun]
    truth: list[dict]              # per (run, sequence, charge, isotope): the expected area


def _demo_scenario(run_index: int, condition_index: int) -> tuple[Scenario, list[dict]]:
    from ..core import chem
    from ..core.isotopes import isotope_pattern

    rng = np.random.default_rng([2026, run_index])
    shift = DEMO_RT_SHIFTS[run_index % len(DEMO_RT_SHIFTS)]
    species, truth = [], []
    for group in DEMO_GROUPS:
        for iso in group:
            pep = chem.parse_peptide(iso.sequence)
            for z, frac in DEMO_CHARGE_FRACTION.items():
                pattern = isotope_pattern(DEMO_ISOTOPES,
                                          composition=chem.ion_composition(pep.composition, z))
                ab = iso.abundance * frac * (iso.fold if condition_index else 1.0) \
                    * float(rng.lognormal(0.0, DEMO_ABUNDANCE_CV))
                sp = Species(f"{iso.sequence} {z}+", pep.neutral_mass, z, iso.rt + shift,
                             iso.mobility[z], abundance=ab, rt_sigma=0.04, n_isotopes=DEMO_ISOTOPES,
                             sequence=pep.residues, msms_variant=0.3 if iso.label == "isoAsp" else 0.0,
                             isotope_pattern=tuple(float(v) for v in pattern))
                species.append(sp)
                truth.append({"sequence": iso.sequence, "label": iso.label, "charge": z,
                              "abundance": ab, "rt": sp.rt, "mobility": sp.mobility,
                              "pattern": [float(v) for v in sp.pattern()]})
    scenario = Scenario(species, n_frames=200, seconds_per_frame=1.2, msms_every=3,
                        noise_points=150, seed=run_index)
    lo, hi = scenario.mobility_range
    grid = np.arange(lo, hi, scenario.scan_step)
    for t, sp in zip(truth, species):
        # Expected XIC area of each isotope: apex intensity x sum over TIMS scans of
        # the mobility profile x the Gaussian RT integral (minutes).
        scans = float(np.exp(-0.5 * ((grid - sp.mobility) / sp.mobility_sigma) ** 2).sum())
        t["areas"] = [sp.abundance * rel * scans * sp.rt_sigma * math.sqrt(2 * math.pi)
                      for rel in t["pattern"]]
    return scenario, truth


def write_demo_study(root: Path) -> DemoStudy:
    """Six synthetic DDA-PASEF runs (3 control, 3 stressed) of two isoAsp/Asp pairs at
    2+ and 3+. isoAsp of VYPDGAGVK is 4x up in "Stressed", of HLVDEPQNLIK 2x down."""
    runs, truth = [], []
    k = 0
    for ci, cond in enumerate(DEMO_CONDITIONS):
        for r in range(DEMO_REPLICATES):
            name = f"{cond[:4]}_{r + 1}"
            scenario, t = _demo_scenario(k, ci)
            d = write_synthetic_d(Path(root), f"{name}.d", scenario)
            runs.append(DemoRun(name, cond, d, scenario))
            truth += [{"run": name, "condition": cond, **row} for row in t]
            k += 1
    return DemoStudy(runs, truth)


def demo_project(study: DemoStudy, dataset_ids: dict[str, str], name: str = "Demo isoAsp study"):
    """The study's project: both isomer groups at 2+ and 3+ (3 isotopes), one replicate
    per run (``dataset_ids``: run name -> registry id), and two conditions. No peaks
    yet: auto-pick finds them. Group 1's isomers carry their expected RT, group 2's
    precursors their expected 1/K0, so peaks are assigned to the right isomer."""
    from ..core.project.model import (
        Condition,
        IsomerGroup,
        Molecule,
        Project,
        Replicate,
        make_precursor,
        new_id,
    )

    p = Project(new_id("proj"), name)
    conds = {c: Condition(new_id("c"), c, is_control=i == 0, slot=i)
             for i, c in enumerate(DEMO_CONDITIONS)}
    p.conditions = list(conds.values())
    for gi, group in enumerate(DEMO_GROUPS):
        g = IsomerGroup(new_id("g"), group[0].sequence)
        for slot, iso in enumerate(group):
            m = Molecule(new_id("m"), "peptide", iso.sequence, sequence=iso.sequence,
                         isomer_label=iso.label, slot=slot,
                         expected_rt=iso.rt if gi == 0 else None)
            for z in DEMO_CHARGE_FRACTION:
                pre = make_precursor(m, z, n_isotopes=3)
                if gi == 1:
                    pre.expected_im = iso.mobility[z]
                m.precursors.append(pre)
            g.molecules.append(m)
        p.groups.append(g)
    for i, run in enumerate(study.runs):
        p.replicates.append(Replicate(new_id("r"), dataset_ids[run.name], run.name,
                                      conds[run.condition].id, order=i))
    return p


# ---- diaPASEF demo: the same study acquired with MS2 windows ---------------------------

DIA_REPLICATES = 2                 # per condition
DIA_WINDOW_WIDTH = 15.0            # m/z


def _dia_windows(species: list[Species]) -> tuple[tuple[float, float, float, float], ...]:
    """One 15-Th window per precursor m/z (and charge), spanning its isomers' 1/K0 ± 0.04,
    so the windows of one frame never share scans: (isolation m/z, width, 1/K0 low, high)."""
    by_mz: dict[float, list[Species]] = {}
    for sp in species:
        by_mz.setdefault(round(sp.mono_mz, 1), []).append(sp)
    out = []
    for mz, sps in sorted(by_mz.items()):
        lo = min(sp.mobility for sp in sps) - 0.04
        hi = max(sp.mobility for sp in sps) + 0.04
        out.append((mz + 2.0, DIA_WINDOW_WIDTH, round(lo, 3), round(hi, 3)))
    return tuple(out)


def _dia_groups(windows) -> tuple[tuple[float, float, float, float], ...]:
    """Order the windows so that each frame's group (consecutive pairs) has disjoint 1/K0
    ranges: greedily pair each window with the next one it does not overlap."""
    left = sorted(windows, key=lambda w: w[2])
    ordered = []
    while left:
        first = left.pop(0)
        mate = next((w for w in left if w[2] > first[3] or w[3] < first[2]), None)
        ordered.append(first)
        if mate is not None:
            left.remove(mate)
            ordered.append(mate)
        elif left:
            ordered.append(first)   # acquired alone: repeat it to fill the pair
    return tuple(ordered)


def write_dia_study(root: Path) -> DemoStudy:
    """Four synthetic diaPASEF runs (2 control, 2 stressed) of the demo study's isomers.

    Fast frames (0.4 s, MS1 and MS2 alternating) so every window is sampled often
    enough to integrate fragment XICs; one window per precursor m/z.
    """
    runs, truth = [], []
    for ci, cond in enumerate(DEMO_CONDITIONS):
        for r in range(DIA_REPLICATES):
            k = ci * DIA_REPLICATES + r
            base, t = _demo_scenario(k, ci)
            windows = _dia_groups(_dia_windows(base.species))
            scenario = Scenario(base.species, n_frames=720, seconds_per_frame=0.4, msms_every=2,
                                noise_points=60, seed=100 + k, ms2_mode="dia",
                                ms2_windows=windows, dia_group_size=2)
            name = f"DIA_{cond[:4]}_{r + 1}"
            d = write_synthetic_d(Path(root), f"{name}.d", scenario)
            runs.append(DemoRun(name, cond, d, scenario))
            truth += [{"run": name, "condition": cond, **row} for row in t]
    return DemoStudy(runs, truth)


def dia_demo_project(study: DemoStudy, dataset_ids: dict[str, str]):
    """The diaPASEF study's project: ``demo_project`` plus, on every precursor, its y
    ions above the precursor m/z (singly charged, y3 and up) as MS2 transitions."""
    from ..core.project.model import MAX_SLOTS, fragment_transitions

    p = demo_project(study, dataset_ids, name="Demo isoAsp study (diaPASEF)")
    for _, m, pre in p.precursors():
        frags = [t for t in fragment_transitions(m, ("y",), (1,), level="ms2", min_ordinal=3)
                 if t.mz > pre.mz][:6]
        for slot, t in enumerate(frags):
            t.slot = slot if slot < MAX_SLOTS else None
        pre.transitions += frags
    return p
