"""De novo sequencing results from other software, matched to an isomer pair's spectra.

Supported: PEAKS "de novo peptides" CSV (``Peptide``, ``ALC (%)``, ``Scan``, ``m/z``,
``z``, ``RT``) and Casanovo mzTab (``sequence``, ``search_engine_score[1]``,
``spectra_ref``, ``exp_mass_to_charge``, ``charge``). Sequences become a peptide plus
canonical mods (``"pos:+delta"``), so the fragment code can use them.

A de novo sequence is *not* an identification: it is labelled as de novo, must match
the pair's precursor mass, and is checked against the spectrum-graph tags.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pyteomics import mass

from ..core.chem import WATER
from .psms import MOD_MASSES, _read_table, make_mod_key

DENOVO_COLUMNS = ["engine", "spectrum_ref", "scan", "peptide", "mods", "sequence_text", "charge",
                  "precursor_mz", "rt", "mobility", "score", "score_raw"]


@dataclass(frozen=True)
class DenovoImportConfig:
    min_score: float = 0.5          # normalised: PEAKS ALC/100, Casanovo score
    precursor_ppm: float = 20.0
    rt_margin: float = 0.05         # minutes, when matching without a precursor id
    mobility_rel: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)


class DenovoFormatError(ValueError):
    pass


_TOKEN = re.compile(r"([A-Z])|\(([+-]?\d+(?:\.\d+)?)\)|\[([^\]]+)\]|([+-]\d+(?:\.\d+)?)")


def parse_denovo_sequence(text: str) -> tuple[str, str]:
    """``(peptide, mods)`` from PEAKS ``M(+15.99)``, inline ``M+15.995``, ProForma
    ``M[Oxidation]`` / ``M[+15.995]`` and N-terminal ``+42.011PEP`` / ``[Acetyl]-PEP``."""
    s = str(text).strip().replace("-", "", 1) if re.match(r"^\[[^\]]+\]-", str(text)) else str(text)
    s = s.strip()
    peptide, mods, pos = [], [], 0
    for tok in _TOKEN.finditer(s):
        letter, paren, bracket, inline = tok.groups()
        if letter:
            peptide.append(letter)
            pos += 1
            continue
        value = paren or inline or bracket
        try:
            delta = float(value)
        except ValueError:
            key = value.strip().lower()
            if key not in MOD_MASSES:
                raise DenovoFormatError(f"modification {value!r} in {text!r} has no known mass")
            delta = MOD_MASSES[key]
        mods.append((pos, f"{delta:+.4f}"))
    mods_str, _ = make_mod_key("".join(peptide), mods)
    return "".join(peptide), mods_str


def sequence_mass(peptide: str, mods: str) -> float:
    from .fragments import _deltas

    return float(sum(mass.std_aa_mass[r] for r in peptide) + WATER + _deltas(peptide, mods).sum())


def _trailing_int(value) -> float:
    m = re.search(r"(\d+)\s*$", str(value))
    return float(m.group(1)) if m else np.nan


def read_peaks_denovo(path: Path) -> pd.DataFrame:
    df = _read_table(path)
    if "Peptide" not in df.columns or not ({"ALC (%)", "Denovo Score"} & set(df.columns)):
        raise DenovoFormatError(f"{path.name}: not a PEAKS de novo export (needs Peptide and "
                                "ALC (%) columns)")
    parsed = df["Peptide"].astype(str).map(parse_denovo_sequence)
    score = pd.to_numeric(df.get("ALC (%)", df.get("Denovo Score")), errors="coerce")
    return pd.DataFrame({
        "engine": "peaks-denovo",
        "spectrum_ref": df.get("Scan", pd.Series("", index=df.index)).astype(str),
        "scan": df.get("Scan", pd.Series("", index=df.index)).map(_trailing_int),
        "peptide": parsed.str[0], "mods": parsed.str[1],
        "sequence_text": df["Peptide"].astype(str),
        "charge": pd.to_numeric(df.get("z"), errors="coerce"),
        "precursor_mz": pd.to_numeric(df.get("m/z"), errors="coerce"),
        "rt": pd.to_numeric(df.get("RT"), errors="coerce"),
        "mobility": pd.to_numeric(df.get("1/k0", df.get("1/K0")), errors="coerce"),
        "score": score / 100.0, "score_raw": score,
    }, columns=DENOVO_COLUMNS)


def read_casanovo(path: Path) -> pd.DataFrame:
    rows, header = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "PSH":
                header = parts[1:]
            elif parts[0] == "PSM" and header:
                rows.append(dict(zip(header, parts[1:])))
    if not rows:
        raise DenovoFormatError(f"{path.name}: no PSM section (not a Casanovo mzTab)")
    df = pd.DataFrame(rows)
    parsed = df["sequence"].map(parse_denovo_sequence)
    score_col = next((c for c in df.columns if c.startswith("search_engine_score")), None)
    score = pd.to_numeric(df[score_col], errors="coerce") if score_col else np.nan
    rt = pd.to_numeric(df.get("retention_time"), errors="coerce") / 60.0
    return pd.DataFrame({
        "engine": "casanovo", "spectrum_ref": df.get("spectra_ref", "").astype(str),
        "scan": df.get("spectra_ref", pd.Series("", index=df.index)).map(_trailing_int),
        "peptide": parsed.str[0], "mods": parsed.str[1], "sequence_text": df["sequence"],
        "charge": pd.to_numeric(df.get("charge"), errors="coerce"),
        "precursor_mz": pd.to_numeric(df.get("exp_mass_to_charge"), errors="coerce"),
        "rt": rt, "mobility": np.nan, "score": np.clip(score, 0, None), "score_raw": score,
    }, columns=DENOVO_COLUMNS)


def read_denovo(path: str | Path, engine: str | None = None) -> pd.DataFrame:
    p = Path(path)
    if engine is None:
        with open(p, encoding="utf-8-sig", errors="replace") as f:
            head = f.readline()
        engine = "casanovo" if head.startswith("MTD") or p.suffix.lower() == ".mztab" \
            else "peaks"
    reader = {"peaks": read_peaks_denovo, "casanovo": read_casanovo}.get(engine)
    if reader is None:
        raise DenovoFormatError(f"unknown de novo engine {engine!r} (peaks, casanovo)")
    df = reader(p)
    df.attrs["engine"] = engine
    return df


def match_denovo(denovo: pd.DataFrame | None, row: dict, msms: dict, precursors: pd.DataFrame,
                 cfg: DenovoImportConfig = DenovoImportConfig()) -> dict | None:
    """The best de novo sequence for one candidate, or None.

    A result belongs to the pair when its scan is one of the precursors assigned to
    either species (and its m/z agrees with that precursor), or -- without a usable
    id -- when m/z, charge, RT and 1/K0 fall inside a species. The sequence's mass must
    match the pair's neutral mass.
    """
    if denovo is None or denovo.empty:
        return None
    ok = (denovo["score"] >= cfg.min_score) & denovo["peptide"].astype(bool)
    d = denovo[ok]
    if d.empty:
        return None
    mono = row["mono_mz"]
    tol = mono * cfg.precursor_ppm * 1e-6
    ids, hits = {}, []
    for side in ("a", "b"):
        for s in (msms.get(side) or {}).get("spectra", []):
            ids[int(s["precursor_id"])] = side
    pre = precursors.set_index("precursor_id") if len(precursors) else None
    for r in d.itertuples():
        side = ids.get(int(r.scan)) if np.isfinite(r.scan) else None
        if side is not None and pre is not None and int(r.scan) in pre.index:
            p = pre.loc[int(r.scan)]
            if not any(np.isfinite(m) and abs(m - r.precursor_mz) <= 2 * tol
                       for m in (p["mz_monoisotopic"], p["mz_largest"])):
                side = None
        if side is None and np.isfinite(r.precursor_mz) and abs(r.precursor_mz - mono) <= tol \
                and r.charge == row["charge"] and np.isfinite(r.rt):
            for key, sname in (("species_a", "a"), ("species_b", "b")):
                sp = row.get(key)
                if sp and sp["rt_start"] - cfg.rt_margin <= r.rt <= sp["rt_end"] + cfg.rt_margin:
                    if np.isfinite(r.mobility) and np.isfinite(sp["mobility"]) and \
                            abs(r.mobility - sp["mobility"]) > cfg.mobility_rel * sp["mobility"]:
                        continue
                    side = sname
                    break
        if side is None:
            continue
        try:
            m = sequence_mass(r.peptide, r.mods)
        except (KeyError, ValueError):
            continue
        hits.append({"side": side, "peptide": r.peptide, "mods": r.mods,
                     "sequence_text": r.sequence_text, "score": float(r.score),
                     "engine": r.engine, "spectrum_ref": r.spectrum_ref,
                     "mass_error_ppm": (m - row["neutral_mass"]) / row["neutral_mass"] * 1e6})
    good = [h for h in hits if abs(h["mass_error_ppm"]) <= cfg.precursor_ppm]
    if not good:
        return {"rejected": hits[:5], "note": "de novo results found for the pair, but none "
                                              "matches its neutral mass"} if hits else None
    seqs: dict[tuple, list] = {}
    for h in good:
        seqs.setdefault((h["peptide"].replace("I", "L"), h["mods"]), []).append(h)
    best_key = max(seqs, key=lambda k: (len({h["side"] for h in seqs[k]}),
                                        max(h["score"] for h in seqs[k])))
    best = max(seqs[best_key], key=lambda h: h["score"])
    best["n_spectra"] = len(seqs[best_key])
    best["sides"] = sorted({h["side"] for h in seqs[best_key]})
    best["alternatives"] = [k[0] for k in seqs if k != best_key][:5]
    return best


def tags_consistent(tags: list[dict], peptide: str, mods: str = "", tol: float = 0.05
                    ) -> bool | None:
    """Whether any spectrum-graph tag (``{tag: [residues], start: prefix mass}``) occurs in
    the sequence at the same prefix mass (I = L). None when there are no tags."""
    if not tags:
        return None
    from .fragments import _deltas

    seq = peptide.replace("I", "L")
    res = np.array([mass.std_aa_mass[r] for r in peptide]) + _deltas(peptide, mods)[1:-1]
    prefix = _deltas(peptide, mods)[0] + np.concatenate([[0.0], np.cumsum(res)])
    for t in tags:
        word = "".join("M" if r == "M(ox)" else r for r in t["tag"]).replace("I", "L")
        for k in range(len(seq) - len(word) + 1):
            if seq[k:k + len(word)] == word and abs(prefix[k] - t["start"]) <= tol:
                return True
    return False
