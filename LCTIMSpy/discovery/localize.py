"""Which fragments change between the two species of an isomer pair -- no identification needed.

Isomers share a sequence, so their DDA-PASEF spectra hold the same fragment m/z;
what an isomerized residue changes is the *relative intensity* of fragments --
chiefly those that contain the altered residue. This module compares every
assigned spectrum of species A with every assigned spectrum of species B:

1. ``normalise_spectrum``  drop the precursor isolation region, keep the top-N peaks,
                           scale to the spectrum's fragment ion current.
2. ``consensus_fragments`` cluster fragment m/z across all spectra of both species and
                           fold 13C isotope peaks into their monoisotopic fragment
                           (which also gives the fragment charge where an isotope is seen).
3. ``fragment_changes``    log2(B/A) per fragment, centred on the median of fragments seen
                           in both species (most fragments do not contain the site); Welch
                           t-test with >= 2 spectra per species, otherwise a noise model
                           fitted on replicate spectra of the run (``NoiseModel``) --
                           reported as indicative. Benjamini-Hochberg within the pair.

The output says which fragment m/z differ; where the site is follows from placing
those fragments on a ladder (phase L2). A difference is evidence, not proof:
fragments far from the site can change too.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..core.chem import NEUTRON, PROTON


@dataclass(frozen=True)
class LocalizeConfig:
    fragment_ppm: float = 20.0
    fragment_da_floor: float = 0.005
    top_n_peaks: int = 150
    min_rel_intensity: float = 0.002     # of a spectrum's fragment ion current
    min_presence: float = 0.5            # share of a species' spectra a fragment must be in
    min_fold_change: float = 1.5         # |B/A| to call a fragment changed
    q_threshold: float = 0.05
    default_log2_sd: float = 0.35        # noise model fallback without replicate spectra
    min_noise_pairs: int = 30            # replicate differences needed to fit the noise model
    max_fragment_charge: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


Spectrum = tuple[np.ndarray, np.ndarray]


def _tol(mz: float, cfg: LocalizeConfig) -> float:
    return max(mz * cfg.fragment_ppm * 1e-6, cfg.fragment_da_floor)


def normalise_spectrum(mz, intensity, cfg: LocalizeConfig, isolation_mz: float | None = None,
                       isolation_width: float | None = None) -> Spectrum:
    """Fragments only (precursor region removed), top-N, as a share of the fragment current."""
    mz = np.asarray(mz, dtype=float)
    it = np.clip(np.asarray(intensity, dtype=float), 0, None)
    if isolation_mz is not None and isolation_width and np.isfinite(isolation_width):
        keep = np.abs(mz - isolation_mz) > isolation_width / 2
        mz, it = mz[keep], it[keep]
    if len(mz) > cfg.top_n_peaks:
        top = np.argsort(it)[-cfg.top_n_peaks:]
        mz, it = mz[top], it[top]
    total = it.sum()
    if total <= 0:
        return np.array([]), np.array([])
    it = it / total
    keep = it >= cfg.min_rel_intensity
    order = np.argsort(mz[keep])
    return mz[keep][order], it[keep][order]


def _cluster(spectra: list[Spectrum], cfg: LocalizeConfig) -> tuple[np.ndarray, np.ndarray]:
    """(centroid m/z, intensity matrix fragments x spectra) of all peaks of ``spectra``."""
    if not spectra:
        return np.array([]), np.zeros((0, 0))
    mz = np.concatenate([s[0] for s in spectra])
    it = np.concatenate([s[1] for s in spectra])
    col = np.concatenate([np.full(len(s[0]), k) for k, s in enumerate(spectra)])
    if not len(mz):
        return np.array([]), np.zeros((0, len(spectra)))
    order = np.argsort(mz)
    mz, it, col = mz[order], it[order], col[order]
    label = np.zeros(len(mz), dtype=int)
    centre_num, centre_den = mz[0] * it[0], it[0]
    for k in range(1, len(mz)):
        centre = centre_num / centre_den if centre_den > 0 else mz[k - 1]
        if mz[k] - centre > _tol(centre, cfg):
            label[k] = label[k - 1] + 1
            centre_num, centre_den = mz[k] * it[k], it[k]
        else:
            label[k] = label[k - 1]
            centre_num += mz[k] * it[k]
            centre_den += it[k]
    n = label[-1] + 1
    matrix = np.zeros((n, len(spectra)))
    np.add.at(matrix, (label, col), it)
    weights = np.bincount(label, weights=it, minlength=n)
    centroid = np.bincount(label, weights=mz * it, minlength=n) / np.where(weights > 0, weights, 1)
    return centroid, matrix


def _fold_isotopes(mz: np.ndarray, matrix: np.ndarray, cfg: LocalizeConfig
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold 13C peaks into their monoisotopic fragment; returns (mz, charge, matrix).

    A peak at +1.00336/z is taken as the isotope of a fragment when it is no more
    intense than a fragment of that mass allows (M+1/M grows ~0.055 per 100 Da;
    twice that is accepted). Charge 0 = no isotope seen, charge unknown.
    """
    mean = matrix.mean(axis=1) if matrix.size else np.zeros(len(mz))
    charge = np.zeros(len(mz), dtype=int)
    absorbed = np.zeros(len(mz), dtype=bool)
    out = matrix.copy()
    for i in range(len(mz)):
        if absorbed[i]:
            continue
        for z in range(cfg.max_fragment_charge, 0, -1):
            head, cur = i, i
            for _ in range(3):                               # M+1, M+2, M+3
                target = mz[cur] + NEUTRON / z
                j = int(np.searchsorted(mz, target - _tol(target, cfg)))
                if j >= len(mz) or abs(mz[j] - target) > _tol(target, cfg) or absorbed[j]:
                    break
                allowed = max(1.0, 0.0011 * (mz[head] - PROTON) * z) * mean[cur]
                if mean[j] > allowed:
                    break
                out[head] += out[j]
                absorbed[j] = True
                charge[head] = z
                cur = j
            if charge[i]:
                break
    keep = ~absorbed
    return mz[keep], charge[keep], out[keep]


def consensus_fragments(spectra_a: list[Spectrum], spectra_b: list[Spectrum],
                        cfg: LocalizeConfig = LocalizeConfig()) -> dict:
    """Fragments of both species on one m/z axis: ``{mz, charge, a, b}`` (a: fragments x
    spectra of A; b: of B), with isotopes folded into the monoisotopic fragment."""
    mz, matrix = _cluster(list(spectra_a) + list(spectra_b), cfg)
    mz, charge, matrix = _fold_isotopes(mz, matrix, cfg)
    n_a = len(spectra_a)
    return {"mz": mz, "charge": charge, "a": matrix[:, :n_a], "b": matrix[:, n_a:]}


class NoiseModel:
    """SD of a fragment's log2 relative intensity between replicate spectra, by intensity.

    Fitted on species that have >= 2 spectra; used when a pair has a single spectrum
    on one side, so no per-fragment variance can be measured.
    """

    def __init__(self, edges: np.ndarray, sds: np.ndarray, n_pairs: int, default: float):
        self.edges, self.sds, self.n_pairs, self.default = edges, sds, n_pairs, default

    @classmethod
    def fit(cls, species_spectra: list[list[Spectrum]], cfg: LocalizeConfig = LocalizeConfig()
            ) -> NoiseModel:
        level, diff = [], []
        for spectra in species_spectra:
            if len(spectra) < 2:
                continue
            _, m = _cluster(spectra[:6], cfg)
            for p in range(m.shape[1]):
                for q in range(p + 1, m.shape[1]):
                    both = (m[:, p] > 0) & (m[:, q] > 0)
                    level.append(np.log10((m[both, p] + m[both, q]) / 2))
                    diff.append(np.log2(m[both, p] / m[both, q]))
        if not diff or sum(len(d) for d in diff) < cfg.min_noise_pairs:
            return cls(np.array([]), np.array([]), 0, cfg.default_log2_sd)
        level, diff = np.concatenate(level), np.concatenate(diff)
        edges = np.quantile(level, [0.25, 0.5, 0.75])
        bins = np.searchsorted(edges, level)
        sds = []
        for b in range(len(edges) + 1):
            d = diff[bins == b]
            # MAD of a difference of two measurements -> SD of one measurement.
            sd = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) if len(d) >= 5 \
                else cfg.default_log2_sd
            sds.append(max(sd, 0.05))
        return cls(edges, np.array(sds), len(diff), cfg.default_log2_sd)

    def sd(self, intensity: np.ndarray) -> np.ndarray:
        intensity = np.asarray(intensity, dtype=float)
        if not len(self.sds):
            return np.full(len(intensity), self.default)
        return self.sds[np.searchsorted(self.edges, np.log10(np.clip(intensity, 1e-12, None)))]

    def to_dict(self) -> dict:
        return {"fitted": bool(len(self.sds)), "n_pairs": self.n_pairs,
                "log2_sd": self.sds.tolist() if len(self.sds) else [self.default]}


def fragment_changes(consensus: dict, cfg: LocalizeConfig = LocalizeConfig(),
                     noise: NoiseModel | None = None) -> tuple[list[dict], dict]:
    """Per-fragment comparison of species B with species A; returns (rows, summary)."""
    from scipy import stats

    from ..core.quant.stats import bh

    a, b, mz, charge = consensus["a"], consensus["b"], consensus["mz"], consensus["charge"]
    n_a, n_b = a.shape[1], b.shape[1]
    summary = {"n_spectra_a": n_a, "n_spectra_b": n_b, "n_fragments": 0, "n_changed": 0,
               "test": None, "indicative": False, "normalisation_log2_shift": 0.0, "notes": []}
    if n_a == 0 or n_b == 0 or not len(mz):
        summary["notes"].append("needs MS/MS of both species")
        return [], summary
    pres_a, pres_b = (a > 0).mean(axis=1), (b > 0).mean(axis=1)
    keep = (pres_a >= cfg.min_presence) | (pres_b >= cfg.min_presence)
    a, b, mz, charge, pres_a, pres_b = a[keep], b[keep], mz[keep], charge[keep], \
        pres_a[keep], pres_b[keep]
    pseudo = cfg.min_rel_intensity / 2
    mean_a, mean_b = a.mean(axis=1), b.mean(axis=1)
    raw = np.log2((mean_b + pseudo) / (mean_a + pseudo))
    shared = (pres_a >= cfg.min_presence) & (pres_b >= cfg.min_presence)
    shift = float(np.median(raw[shared])) if shared.sum() >= 3 else 0.0
    lr = raw - shift
    only_a = (pres_a >= cfg.min_presence) & (pres_b == 0)
    only_b = (pres_b >= cfg.min_presence) & (pres_a == 0)

    if n_a >= 2 and n_b >= 2:
        la = np.log2(a + pseudo)
        lb = np.log2(b + pseudo) - shift
        with np.errstate(all="ignore"):
            p = stats.ttest_ind(lb, la, axis=1, equal_var=False).pvalue
            se = np.sqrt(la.var(axis=1, ddof=1) / n_a + lb.var(axis=1, ddof=1) / n_b)
        flat = ~np.isfinite(p)                     # identical values on both sides
        p[flat] = np.where(np.abs(lr[flat]) > 0, 0.0, 1.0)
        summary["test"] = "Welch t-test on log2 relative intensity"
    else:
        model = noise or NoiseModel(np.array([]), np.array([]), 0, cfg.default_log2_sd)
        se = model.sd((mean_a + mean_b) / 2) * np.sqrt(1 / n_a + 1 / n_b)
        se = np.maximum(se, 1e-3)
        p = 2 * stats.norm.sf(np.abs(lr) / se)
        summary["test"] = ("noise model from replicate spectra" if model.n_pairs
                           else f"default noise (log2 SD {model.default:g})")
        summary["indicative"] = True
        summary["notes"].append("single spectrum for a species: changes are indicative")
    p = np.where(only_a | only_b, np.nan, p)
    q = bh(p)
    changed = ((q <= cfg.q_threshold) & (np.abs(lr) >= np.log2(cfg.min_fold_change))) \
        | only_a | only_b
    rows = []
    for k in range(len(mz)):
        presence = "A only" if only_a[k] else "B only" if only_b[k] else "both"
        rows.append({
            "mz": float(mz[k]), "charge": int(charge[k]) or None,
            "rel_a": float(mean_a[k]), "rel_b": float(mean_b[k]),
            "log2_ratio": None if presence != "both" else float(lr[k]),
            "se": float(se[k]) if np.isfinite(se[k]) else None,
            "p": None if not np.isfinite(p[k]) else float(p[k]),
            "q": None if not np.isfinite(q[k]) else float(q[k]),
            "presence_a": float(pres_a[k]), "presence_b": float(pres_b[k]),
            "presence": presence, "changed": bool(changed[k]),
        })
    summary.update(n_fragments=len(rows), n_changed=int(changed.sum()),
                   normalisation_log2_shift=shift)
    if shared.sum() < 3:
        summary["notes"].append("fewer than 3 shared fragments: ratios not normalised")
    return rows, summary
