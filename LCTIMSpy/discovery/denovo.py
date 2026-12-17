"""Database-free fragment ladders and isomerized-site localisation.

**Ladder.** The two species of an isomer pair share a sequence, so their fragments
(``localize.fragment_changes`` rows, which pool both) are read together as a
spectrum graph in *prefix-mass* space -- the summed residue mass from the N-terminus:

    b ion of singly-charged m/z m  ->  prefix  m - H+
    y ion of singly-charged m/z m  ->  prefix  M + H+ - m        (M = precursor neutral mass)

Every fragment is placed under both hypotheses; nodes within tolerance merge (a b
and a y at one prefix are complementary and score a bonus). Edges join nodes one
residue apart, two residues apart (composition known, order not), or by an
unexplained mass gap. The best-scoring path from the N-terminus (0, or an N-terminal
modification) to the C-terminus (M - H2O, or minus C-terminal amidation) is the
ladder; its edges are *segments* of the unknown sequence. The y offset (H2O) breaks
the b/y mirror symmetry, so the path is oriented.

**Site.** For a segment (L, R] in prefix space, a b ion at prefix P contains it when
P >= R; a y ion when P <= L. Isomerization changes fragments that contain the site,
so for every segment a variance-step likelihood is computed: log2 ratios of
containing fragments ~ N(0, se^2 + tau^2); of site-free fragments ~ a robust mixture
mostly N(0, se^2 + eps^2) (far fragments may change through conformation). The
segment posterior (prior from the mode's residue constraint) gives a best segment,
a credible bracket and a confidence. This is evidence, not structure: epimer CID
differences are not a clean step, and a de novo ladder is not an identification.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
from pyteomics import mass

from ..core.chem import PROTON, WATER

RESIDUES = {k: v for k, v in mass.std_aa_mass.items() if k not in ("I", "J", "O", "U")}
EXTRA_RESIDUES = {"M(ox)": 131.040485 + 15.994915}
PYRO_GLU = 111.032028                      # N-terminal Q - NH3 = E - H2O
CHIRAL = set(RESIDUES) - {"G"}             # epimerisable residues (any but Gly)
ISOASP = {"D", "N"}                        # isoAsp / D-Asp come from Asp or Asn


@dataclass(frozen=True)
class DenovoConfig:
    fragment_ppm: float = 20.0
    fragment_da_floor: float = 0.005
    n_term_deltas: tuple[float, ...] = (0.0, 42.010565)      # free, acetyl
    c_term_deltas: tuple[float, ...] = (0.0, -0.984016)       # acid, amide
    oxidized_met: bool = True
    pyro_glu: bool = True
    min_intensity: float = 0.002            # node score floor reference (share of current)
    complement_bonus: float = 1.0
    two_residue_penalty: float = 0.5
    gap_penalty: float = 2.0
    modified_terminus_penalty: float = 0.5
    min_tag_length: int = 3
    # localisation
    mode: str = "auto"                      # auto | isoasp | epimer | any
    disallowed_prior: float = 0.05          # prior weight of segments the mode excludes
    eps_log2: float = 0.15                  # site-free fragments' extra spread
    far_change_fraction: float = 0.1        # site-free fragments allowed to change anyway
    min_effect_log2: float = 1.0            # tau floor
    credible_mass: float = 0.8
    min_informative: int = 3
    min_evidence: float = 2.0               # log-likelihood ratio over "no site"
    # A spectrum-graph path whose nodes are rarely seen as both b and y may be a chance
    # chain through noise peaks: its localisation is capped at "low".
    min_complementary: float = 0.2
    presence_log2_cap: float = 4.0

    def to_dict(self) -> dict:
        return asdict(self)


def _tol(m: float, cfg: DenovoConfig) -> float:
    return max(abs(m) * cfg.fragment_ppm * 1e-6, cfg.fragment_da_floor)


def _residue_tables(cfg: DenovoConfig):
    single = dict(RESIDUES)
    if cfg.oxidized_met:
        single.update(EXTRA_RESIDUES)
    names = sorted(single, key=single.get)
    masses = np.array([single[n] for n in names])
    pairs: dict[float, list[str]] = {}
    for a, b in itertools.combinations_with_replacement(names, 2):
        pairs.setdefault(round(single[a] + single[b], 4), []).append(f"{a}+{b}")
    pair_masses = np.array(sorted(pairs))
    pair_names = [pairs[m] for m in pair_masses]
    return names, masses, pair_masses, pair_names


def _match(d: float, table: np.ndarray, tol: float) -> list[int]:
    lo, hi = np.searchsorted(table, [d - tol, d + tol])
    return list(range(lo, hi))


def singly_charged(mz: float, charge: int | None) -> float:
    z = charge or 1
    return (mz - PROTON) * z + PROTON


@dataclass
class _Node:
    prefix: float
    supports: list            # (fragment index, "b" | "y")
    kind: str = "peak"        # peak | start | end
    delta: float = 0.0        # terminal modification of a start/end node


def _nodes(fragments: list[dict], neutral_mass: float, cfg: DenovoConfig) -> list[_Node]:
    end_base = neutral_mass - WATER
    raw = []
    for i, f in enumerate(fragments):
        m1 = singly_charged(f["mz"], f.get("charge"))
        for series, p in (("b", m1 - PROTON), ("y", neutral_mass + PROTON - m1)):
            if 50.0 < p < end_base - 50.0:
                raw.append((p, i, series))
    raw.sort()
    nodes: list[_Node] = []
    for p, i, series in raw:
        if nodes and nodes[-1].kind == "peak" and p - nodes[-1].prefix <= 2 * _tol(p, cfg):
            n = nodes[-1]
            k = len(n.supports)
            n.prefix = (n.prefix * k + p) / (k + 1)
            n.supports.append((i, series))
        else:
            nodes.append(_Node(p, [(i, series)]))
    starts = [_Node(d, [], "start", d) for d in cfg.n_term_deltas]
    ends = [_Node(end_base - d, [], "end", d) for d in cfg.c_term_deltas]
    return sorted(starts + nodes + ends, key=lambda n: (n.prefix, n.kind != "start"))


def _node_score(node: _Node, fragments: list[dict], cfg: DenovoConfig) -> float:
    if node.kind != "peak":
        return 0.0
    score = 0.0
    for i, _ in node.supports:
        f = fragments[i]
        rel = (f.get("rel_a", 0.0) + f.get("rel_b", 0.0)) / 2
        score += max(0.2, float(np.log10(max(rel, 1e-9) / cfg.min_intensity)))
    if {s for _, s in node.supports} == {"b", "y"}:
        score += cfg.complement_bonus
    return score


def spectrum_graph_ladder(fragments: list[dict], neutral_mass: float,
                          cfg: DenovoConfig = DenovoConfig()) -> dict | None:
    """Best N- to C-terminal path through the fragments (see module docstring).

    Returns ``{segments, nodes, tags, coverage, sequence}`` or None when there are
    no fragments. ``segments[k]`` = ``{start, end, label, residues, n_residues,
    kind: residue|pair|gap|n-term}``; ``nodes`` are the path's fragment nodes with
    their supporting fragments and series.
    """
    if not fragments or not np.isfinite(neutral_mass):
        return None
    names, masses, pair_masses, pair_names = _residue_tables(cfg)
    nodes = _nodes(fragments, neutral_mass, cfg)
    scores = np.array([_node_score(n, fragments, cfg) for n in nodes])
    n = len(nodes)
    incoming: list[list] = [[] for _ in range(n)]          # (i, weight, label) per node j
    for j in range(n):
        if nodes[j].kind == "start":
            continue
        for i in range(j):
            if nodes[i].kind == "end":
                continue
            d = nodes[j].prefix - nodes[i].prefix
            tol = _tol(nodes[i].prefix + 100, cfg) + _tol(nodes[j].prefix + 100, cfg)
            if d < 57.02146 - tol:
                continue
            options = []
            hits = _match(d, masses, tol)
            if hits:
                options.append((0.0, ("residue", [names[h] for h in hits])))
            if nodes[i].kind == "start" and cfg.pyro_glu and abs(d - PYRO_GLU) <= tol:
                options.append((0.0, ("residue", ["pE"])))
            ph = _match(d, pair_masses, tol)
            if ph:
                options.append((-cfg.two_residue_penalty,
                                ("pair", sorted({x for h in ph for x in pair_names[h]}))))
            options.append((-cfg.gap_penalty, ("gap", [])))
            w, label = max(options, key=lambda o: o[0])
            if nodes[j].kind == "end" and nodes[j].delta:
                w -= cfg.modified_terminus_penalty
            incoming[j].append((i, w, label))

    def best_path(scores):
        best = np.full(n, -np.inf)
        back = np.full(n, -1)
        edge: list = [None] * n
        for j, nd in enumerate(nodes):
            if nd.kind == "start":
                best[j] = -cfg.modified_terminus_penalty if nd.delta else 0.0
                continue
            for i, w, label in incoming[j]:
                if np.isfinite(best[i]) and best[i] + w + scores[j] > best[j]:
                    best[j], back[j], edge[j] = best[i] + w + scores[j], i, label
        ends = [j for j in range(n) if nodes[j].kind == "end" and np.isfinite(best[j])]
        if not ends:
            return None, edge
        path = [max(ends, key=lambda k: best[k])]
        while back[path[-1]] >= 0:
            path.append(int(back[path[-1]]))
        return path[::-1], edge

    # Each fragment has a b and a y reading, and the mirror image of a ladder (offset by
    # H2O) is as well supported as the ladder itself. A path may use a fragment once:
    # where it uses one twice, the node joined by more unexplained gaps is demoted.
    for _ in range(8):
        path, edge = best_path(scores)
        if path is None:
            return None
        gaps = {k: sum(1 for e in (edge[k], edge[path[p + 1]] if p + 1 < len(path) else None)
                       if e and e[0] == "gap") for p, k in enumerate(path)}
        used, demote = {}, set()
        for k in path:
            for i, _ in nodes[k].supports:
                if i in used and used[i] != k:
                    other = used[i]
                    demote.add(k if (gaps[k], -scores[k]) >= (gaps[other], -scores[other])
                               else other)
                used[i] = k
        if not demote:
            break
        for k in demote:
            scores[k] = -1.0
    segments = []
    if nodes[path[0]].delta:
        segments.append({"start": 0.0, "end": nodes[path[0]].prefix, "kind": "n-term",
                         "residues": [], "n_residues": 0,
                         "label": f"[{nodes[path[0]].delta:+.2f}]"})
    for a, b in zip(path, path[1:]):
        kind, options = edge[b]
        d = nodes[b].prefix - nodes[a].prefix
        if kind == "residue":
            label = "/".join(o.replace("L", "L/I") if o == "L" else o for o in options)
            nres = 1
        elif kind == "pair":
            label = "{" + " | ".join(options) + "}"
            nres = 2
        else:
            label = f"[{d:.2f}]"
            nres = None
        segments.append({"start": nodes[a].prefix, "end": nodes[b].prefix, "kind": kind,
                         "residues": options, "n_residues": nres, "label": label})
    end_node = nodes[path[-1]]
    if end_node.delta:
        segments.append({"start": end_node.prefix, "end": end_node.prefix, "kind": "c-term",
                         "residues": [], "n_residues": 0,
                         "label": f"[{-end_node.delta:+.2f}]"})
    peak_nodes = [{"prefix": nodes[k].prefix, "supports": nodes[k].supports}
                  for k in path if nodes[k].kind == "peak"]
    total = neutral_mass - WATER
    covered = sum(s["end"] - s["start"] for s in segments if s["kind"] in ("residue", "pair"))
    tags, tag_pos, run, run_start = [], [], [], None
    for s in segments + [{"kind": "stop"}]:
        if s["kind"] == "residue" and len(s["residues"]) == 1:
            if not run:
                run_start = s["start"]
            run.append(s["residues"][0])
            continue
        if len(run) >= cfg.min_tag_length:
            tags.append("".join(r if len(r) == 1 else f"({r})" for r in run))
            tag_pos.append({"tag": list(run), "start": run_start})
        run = []
    both = sum(1 for nd in peak_nodes if {x for _, x in nd["supports"]} == {"b", "y"})
    return {"segments": segments, "nodes": peak_nodes, "tags": tags, "tag_positions": tag_pos,
            "complementary_fraction": both / len(peak_nodes) if peak_nodes else 0.0,
            "coverage": float(covered / total) if total > 0 else 0.0,
            "sequence": "".join(_seg_text(s) for s in segments),
            "source": "spectrum graph"}


def _seg_text(s: dict) -> str:
    if s["kind"] == "residue":
        r = s["residues"]
        if len(r) == 1:
            return "L/I" if r[0] == "L" else (r[0] if len(r[0]) == 1 else f"({r[0]})")
        return "(" + "/".join(r) + ")"
    return s["label"]


def sequence_ladder(peptide: str, mods: str, fragments: list[dict], neutral_mass: float,
                    cfg: DenovoConfig = DenovoConfig()) -> dict:
    """The same ladder structure for a known (e.g. de novo) sequence, with the
    fragments matched to its b/y ions (1+ and 2+)."""
    from .fragments import _deltas

    res = np.array([mass.std_aa_mass[r] for r in peptide]) + _deltas(peptide, mods)[1:-1]
    nterm = _deltas(peptide, mods)[0]
    prefix = nterm + np.concatenate([[0.0], np.cumsum(res)])
    segments = []
    if nterm:
        segments.append({"start": 0.0, "end": nterm, "kind": "n-term", "residues": [],
                         "n_residues": 0, "label": f"[{nterm:+.2f}]"})
    for k, r in enumerate(peptide):
        segments.append({"start": float(prefix[k]), "end": float(prefix[k + 1]),
                         "kind": "residue", "residues": [r], "n_residues": 1,
                         "label": "L/I" if r in "LI" else r})
    nodes = {}
    for i, f in enumerate(fragments):
        m1 = singly_charged(f["mz"], f.get("charge"))
        for series, p in (("b", m1 - PROTON), ("y", neutral_mass + PROTON - m1)):
            k = int(np.argmin(np.abs(prefix[1:-1] - p))) + 1 if len(prefix) > 2 else None
            if k is not None and abs(prefix[k] - p) <= 2 * _tol(m1, cfg):
                nodes.setdefault(k, []).append((i, series))
    return {"segments": segments,
            "nodes": [{"prefix": float(prefix[k]), "supports": v} for k, v in sorted(nodes.items())],
            "tags": [], "coverage": 1.0,
            "sequence": "".join("L/I" if r in "LI" else r for r in peptide),
            "source": "sequence"}


# ---- localisation ----------------------------------------------------------------------------


def _log_norm(x, var):
    return -0.5 * (np.log(2 * np.pi * var) + x * x / var)


def _informative(ladder: dict, fragments: list[dict], cfg: DenovoConfig) -> list[dict]:
    out = []
    for node in ladder["nodes"]:
        for i, series in node["supports"]:
            f = fragments[i]
            r = f.get("log2_ratio")
            if r is None:
                if f.get("presence") == "A only":
                    r = -cfg.presence_log2_cap
                elif f.get("presence") == "B only":
                    r = cfg.presence_log2_cap
                else:
                    continue
            se = f.get("se")
            out.append({"index": i, "mz": f["mz"], "series": series, "prefix": node["prefix"],
                        "log2_ratio": float(r), "se": float(se) if se else 0.3,
                        "changed": bool(f.get("changed"))})
    return out


def _allowed(seg: dict, mode: str) -> bool:
    if seg["kind"] in ("n-term", "c-term"):
        return False
    if mode == "any":
        return True
    if seg["kind"] == "gap":
        return True                                   # unknown residues: cannot exclude
    allowed = ISOASP if mode == "isoasp" else CHIRAL
    names = [x for opt in seg["residues"] for x in opt.split("+")]
    return any(x in allowed or x == "M(ox)" and "M" in allowed for x in names)


def _ion_labels(ladder: dict, info: list[dict]) -> None:
    """b/y numbers where the residue count to the respective terminus is known."""
    segs = [s for s in ladder["segments"] if s["kind"] in ("residue", "pair", "gap")]
    for f in info:
        before = [s for s in segs if s["end"] <= f["prefix"] + 1e-6]
        after = [s for s in segs if s["start"] >= f["prefix"] - 1e-6]
        side = before if f["series"] == "b" else after
        counts = [s["n_residues"] for s in side]
        f["label"] = (f"{f['series']}{sum(counts)}" if all(c is not None for c in counts)
                      else f"{f['series']}?")


def localize_site(ladder: dict | None, fragments: list[dict], mode: str,
                  cfg: DenovoConfig = DenovoConfig()) -> dict:
    """Posterior over the ladder's segments for the isomerized residue."""
    out = {"mode": mode, "segments": [], "fragments": [], "bracket": None, "best_segment": None,
           "residues": [], "evidence_log_lr": None, "confidence": "not localisable", "notes": []}
    if ladder is None:
        out["notes"].append("no fragment ladder could be read")
        return out
    info = _informative(ladder, fragments, cfg)
    _ion_labels(ladder, info)
    segs = ladder["segments"]
    out["fragments"] = info
    candidates = [k for k, s in enumerate(segs) if s["kind"] in ("residue", "pair", "gap")]
    out["segments"] = [dict(s, posterior=0.0, allowed=_allowed(s, mode)) for s in segs]
    if len(info) < cfg.min_informative:
        out["notes"].append(f"{len(info)} ladder fragments with a measured ratio "
                            f"(need {cfg.min_informative})")
        return out
    r = np.array([f["log2_ratio"] for f in info])
    se2 = np.array([f["se"] for f in info]) ** 2
    changed = np.array([f["changed"] for f in info])
    tau2 = max(cfg.min_effect_log2,
               float(np.sqrt(np.mean(r[changed] ** 2))) if changed.any() else 0.0) ** 2
    free_ll = np.logaddexp(np.log(1 - cfg.far_change_fraction) + _log_norm(r, se2 + cfg.eps_log2 ** 2),
                           np.log(cfg.far_change_fraction) + _log_norm(r, se2 + tau2))
    contain_ll = _log_norm(r, se2 + tau2)
    prefix = np.array([f["prefix"] for f in info])
    is_b = np.array([f["series"] == "b" for f in info])
    ll, prior = [], []
    for k in candidates:
        s = segs[k]
        tol = 0.02
        contains = np.where(is_b, prefix >= s["end"] - tol, prefix <= s["start"] + tol)
        ll.append(float(np.sum(np.where(contains, contain_ll, free_ll))))
        nres = s["n_residues"] or max(1, round((s["end"] - s["start"]) / 110))
        prior.append(nres * (1.0 if out["segments"][k]["allowed"] else cfg.disallowed_prior))
    ll, prior = np.array(ll), np.array(prior)
    logpost = ll + np.log(prior)
    post = np.exp(logpost - logpost.max())
    post /= post.sum()
    null = float(np.sum(free_ll))
    best = int(np.argmax(post))
    out["evidence_log_lr"] = float(ll[best] - null)
    for k, p in zip(candidates, post):
        out["segments"][k]["posterior"] = float(p)
    # smallest contiguous run of segments holding the credible mass
    width, lo_best, hi_best = len(post) + 1, 0, len(post) - 1
    for lo in range(len(post)):
        acc = 0.0
        for hi in range(lo, len(post)):
            acc += post[hi]
            if acc >= cfg.credible_mass:
                if hi - lo < width:
                    width, lo_best, hi_best = hi - lo, lo, hi
                break
    bracket = [candidates[k] for k in range(lo_best, hi_best + 1)]
    best_seg = candidates[best]
    for f in info:
        s = segs[best_seg]
        f["contains_best"] = bool(f["prefix"] >= s["end"] - 0.02 if f["series"] == "b"
                                  else f["prefix"] <= s["start"] + 0.02)
    names = []
    for k in bracket:
        s = segs[k]
        for opt in s["residues"] or ([f"unsequenced {s['end'] - s['start']:.2f} Da"]
                                     if s["kind"] == "gap" else []):
            for x in opt.split("+"):
                if x not in names:
                    names.append(x)
    allowed_set = None if mode == "any" else ISOASP if mode == "isoasp" else CHIRAL
    if allowed_set is not None:
        kept = [x for x in names if x in allowed_set or x == "M(ox)" or x.startswith("unsequenced")]
        if not kept:
            out["notes"].append(f"no {'D/N' if mode == 'isoasp' else 'chiral'} residue in the "
                                "bracket: the site may be elsewhere or the ladder wrong")
        names = kept or names
    index = _residue_index(segs, bracket)
    text = "".join(_seg_text(segs[k]) for k in bracket)
    where = (f"residue {index[0]}" if index and len(index) == 1
             else f"residues {index[0]}-{index[-1]}" if index else "unnumbered segment")
    out.update(best_segment=best_seg, bracket={"segments": bracket,
                                               "posterior": float(post[lo_best:hi_best + 1].sum()),
                                               "residue_index": index,
                                               "label": f"{text} ({where})"},
               residues=names)
    n_res = [segs[k]["n_residues"] for k in bracket]
    known = all(x is not None for x in n_res)
    if out["evidence_log_lr"] < cfg.min_evidence or not changed.any():
        out["confidence"] = "not localisable"
        out["notes"].append("no site-consistent change between the species' fragments")
    elif known and sum(n_res) == 1 and post[best] >= 0.9:
        out["confidence"] = "high"
    elif known and sum(n_res) <= 3:
        out["confidence"] = "moderate"
    else:
        out["confidence"] = "low"
    if ladder.get("source") == "spectrum graph" and out["confidence"] in ("high", "moderate") \
            and ladder.get("complementary_fraction", 1.0) < cfg.min_complementary:
        out["confidence"] = "low"
        out["notes"].append(f"few complementary b/y pairs on the ladder "
                            f"({ladder['complementary_fraction']:.0%}): ladder uncertain")
    out["notes"].append("putative: fragment intensity changes localise a region, not a structure")
    return out


def _residue_index(segs: list[dict], bracket: list[int]) -> list[int] | None:
    """1-based residue numbers of the bracket, when every residue before it is counted."""
    count = 0
    for k, s in enumerate(segs):
        if k == bracket[0]:
            break
        if s["kind"] in ("residue", "pair", "gap"):
            if s["n_residues"] is None:
                return None
            count += s["n_residues"]
    span = sum(segs[k]["n_residues"] or 0 for k in bracket)
    if any(segs[k]["n_residues"] is None for k in bracket):
        return None
    return list(range(count + 1, count + span + 1))


def choose_mode(requested: str, isomerization_family: list | None) -> tuple[str, str]:
    """``auto`` -> isoasp when the MS1 Asn/Asp family is present, else epimer."""
    if requested != "auto":
        return requested, "set by the user"
    if isomerization_family:
        return "isoasp", "Asn/Asp isomerization family in MS1"
    return "epimer", "no Asn/Asp family in MS1: any chiral residue"


def localize_candidate(row: dict, fragments: list[dict], denovo_hit: dict | None,
                       cfg: DenovoConfig = DenovoConfig()) -> dict:
    """Ladder (imported de novo sequence or spectrum graph) + site posterior for one pair."""
    from .denovo_import import tags_consistent

    mode, reason = choose_mode(cfg.mode, row.get("isomerization_family"))
    graph = spectrum_graph_ladder(fragments, row["neutral_mass"], cfg)
    ladder, notes, imported = graph, [], None
    if denovo_hit and "peptide" in denovo_hit:
        consistent = tags_consistent(graph["tag_positions"] if graph else [],
                                     denovo_hit["peptide"], denovo_hit["mods"])
        imported = dict(denovo_hit, consistent=consistent)
        if consistent is False:
            notes.append(f"de novo sequence {denovo_hit['sequence_text']} disagrees with the "
                         "spectrum-graph tags; the spectrum graph is used")
        else:
            ladder = sequence_ladder(denovo_hit["peptide"], denovo_hit["mods"], fragments,
                                     row["neutral_mass"], cfg)
            ladder["source"] = f"de novo ({denovo_hit['engine']})"
    elif denovo_hit:
        notes.append(denovo_hit.get("note", "de novo results rejected"))
    out = localize_site(ladder, fragments, mode, cfg)
    out["mode_reason"] = reason
    out["notes"] = notes + out["notes"]
    out["denovo"] = imported
    out["ladder"] = None if ladder is None else {
        k: ladder.get(k) for k in ("sequence", "tags", "coverage", "complementary_fraction",
                                   "source")}
    if graph is not None and ladder is not graph:
        out["spectrum_graph"] = {k: graph[k] for k in ("sequence", "tags", "coverage",
                                                       "complementary_fraction")}
    return out
