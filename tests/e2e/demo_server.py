"""Serve the GUI over three synthetic, already-extracted replicates.

    python -m tests.e2e.demo_server [--port 8799] [--token TOKEN] [--root DIR]

Used by the Playwright tests, and handy for trying the interface without real
timsTOF data or the Bruker SDK. Each replicate holds an isomer pair for two
fragment ions (m/z 500.25 and 700.40) eluting at 0.40 and 0.80 min.

For the Discovery screen there is also a synthetic DDA-PASEF run with known
isomer pairs (``PASEF_isomers.d``) and a PEAKS export of its PSMs
(``PASEF_isomers.psms.csv``, next to it in the data folder).

Demo study v2 (the project document): six DDA-PASEF runs, 3 "Control" and 3
"Stressed" (``study/Cont_1.d`` ...), of two isoAsp/Asp pairs at 2+ and 3+, and
the project ``study/demo_study.lctims`` over them, which is opened at start-up.

The same study acquired with diaPASEF (``dia/DIA_Cont_1.d`` ...: four runs, MS2
windows extracted) and its project ``dia/demo_dia.lctims``, whose precursors carry
y ions as MS2 transitions -- File > Open it to try MS2 fragment chromatograms.

Sequence -> isomers: two DDA-PASEF runs of VYPNGAGVDK and its Asn/Asp family
(``isoforms/Isoforms_1.d``, ``Isoforms_2.d``: a co-eluting epimer, isoAsp and Asp at
N4, a succinimide) and a CID-TIMS run of the same sample 0.4 min later on the gradient
(``Isoforms_CID.d``). Not in any project: the guided view adds them.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from LCTIMSpy.core.chem import PROTON
from LCTIMSpy.core.config import ExtractionConfig
from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.core.project import save_project
from LCTIMSpy.discovery.denovo_import import sequence_mass
from LCTIMSpy.discovery.synthetic import (
    Scenario,
    SyntheticFrameSource,
    demo_project,
    dia_demo_project,
    write_demo_study,
    write_dia_study,
    write_synthetic_d,
)
from LCTIMSpy.server.app import create_app
from LCTIMSpy.server.registry import DatasetRegistry
from LCTIMSpy.server.runner import bind_loopback, make_server, url_for
from LCTIMSpy.server.settings import ServerSettings
from tests.api.test_discovery_api import SPECIES, write_peaks_csv
from tests.conftest import FakeFrameSource, make_fake_d
from tests.unit.test_cid_confirm import PAIR, SEQ, SHIFT, _shifted
from tests.unit.test_isoforms import species as isoform_species

DISCOVERY_RUN = "PASEF_isomers.d"
STUDY_PROJECT = "demo_study.lctims"
DIA_PROJECT = "demo_dia.lctims"
LOCALIZATION_DDA = "Localization_DDA.d"
LOCALIZATION_CID = "Localization_CID.d"
ISOFORM_RUNS = ("Isoforms_1.d", "Isoforms_2.d")
ISOFORM_CID = "Isoforms_CID.d"


def build(root: Path) -> ServerSettings:
    settings = ServerSettings(cache_dir=root / "cache", state_dir=root / "state",
                              scratch_dir=root / "scratch")
    cache = Cache(settings.cache_dir)
    registry = DatasetRegistry(settings.state_dir, cache)
    for i in range(3):
        d = make_fake_d(root / "data", f"RH59{56 + i}.d")
        extract_to_cache(d, cache=cache, frame_source=FakeFrameSource(seed=i))
        registry.add(str(d), group="isoAsp")
    scenario = Scenario(SPECIES, n_frames=500, seconds_per_frame=1.0, msms_every=3,
                        isolation_scans=30)
    d = write_synthetic_d(root / "data", DISCOVERY_RUN, scenario)
    extract_to_cache(d, cache=cache, frame_source=SyntheticFrameSource(scenario))
    registry.add(str(d), group="discovery")
    write_peaks_csv(root / "data" / "PASEF_isomers.psms.csv", SPECIES, run=DISCOVERY_RUN)
    # One more, deliberately not extracted, to show the "Extract" state.
    registry.add(str(make_fake_d(root / "data", "RH5961.d")))
    build_study(root, cache, registry)
    build_dia_study(root, cache, registry)
    build_localization(root, cache, registry)
    build_isoforms(root, cache, registry)
    return settings


def build_localization(root: Path, cache: Cache, registry: DatasetRegistry) -> None:
    """An unidentified isomer pair with a known site (SITE in tests/unit/test_cid_confirm.py):
    its DDA-PASEF run, an in-source-CID (CID-TIMS) run of the same sample whose gradient is
    shifted, and a PEAKS de novo CSV. Synthetic data shows the views work, not the chemistry."""
    folder = root / "data" / "localization"
    dda = Scenario(PAIR, n_frames=420, seconds_per_frame=1.0, msms_every=3)
    cid = Scenario(_shifted(PAIR, SHIFT), n_frames=420, seconds_per_frame=1.0,
                   in_source_cid=True, cid_yield=0.4, site_mobility_shift=0.03)
    for name, sc in ((LOCALIZATION_DDA, dda), (LOCALIZATION_CID, cid)):
        d = write_synthetic_d(folder, name, sc)
        extract_to_cache(d, cache=cache, frame_source=SyntheticFrameSource(sc))
        registry.add(str(d), group="localization")
    mz = (sequence_mass(SEQ, "") + 2 * PROTON) / 2
    (folder / "Localization_DDA.denovo.csv").write_text(
        f"Scan,Peptide,ALC (%),m/z,z,RT\nF1:3,{SEQ},90,{mz:.4f},2,2.0\n", encoding="utf-8")


def build_isoforms(root: Path, cache: Cache, registry: DatasetRegistry) -> None:
    """The sequence -> isomers demo: a peptide's Asn/Asp family in two DDA-PASEF runs and a
    CID-TIMS run (tests/unit/test_isoforms.py). Synthetic data shows the views work, not
    the chemistry."""
    folder = root / "data" / "isoforms"
    runs = [(name, Scenario(isoform_species(jitter), n_frames=300, seconds_per_frame=1.0,
                            msms_every=3, seed=i))
            for i, (name, jitter) in enumerate(zip(ISOFORM_RUNS, (0.0, 0.03)))]
    runs.append((ISOFORM_CID, Scenario(_shifted(isoform_species(), 0.4), n_frames=300,
                                       seconds_per_frame=1.0, seed=7, in_source_cid=True,
                                       cid_yield=0.4, site_mobility_shift=0.03)))
    for name, sc in runs:
        d = write_synthetic_d(folder, name, sc)
        extract_to_cache(d, cache=cache, frame_source=SyntheticFrameSource(sc))
        registry.add(str(d), group="isoforms")


def build_study(root: Path, cache: Cache, registry: DatasetRegistry) -> Path:
    """Demo study v2: extracted runs, registered with their condition, and its project."""
    study = write_demo_study(root / "data" / "study")
    ids = {}
    for run in study.runs:
        extract_to_cache(run.d_path, cache=cache, frame_source=SyntheticFrameSource(run.scenario))
        ids[run.name] = registry.add(str(run.d_path), group=run.condition).id
    return save_project(demo_project(study, ids), root / "data" / "study" / STUDY_PROJECT)


def build_dia_study(root: Path, cache: Cache, registry: DatasetRegistry) -> Path:
    """The diaPASEF demo: runs extracted with their MS2 windows, and its project."""
    study = write_dia_study(root / "data" / "dia")
    ids = {}
    for run in study.runs:
        extract_to_cache(run.d_path, ExtractionConfig(ms2=True), cache=cache,
                         frame_source=SyntheticFrameSource(run.scenario))
        ids[run.name] = registry.add(str(run.d_path), group=f"DIA {run.condition}").id
    return save_project(dia_demo_project(study, ids), root / "data" / "dia" / DIA_PROJECT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--token", default="demo")
    ap.add_argument("--root", default=None, help="state folder (default: a fresh temp dir)")
    args = ap.parse_args()

    root = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="lctims-demo-"))
    if args.root and root.exists():
        shutil.rmtree(root)
    settings = build(root)
    settings.token = args.token or None
    sock = bind_loopback(args.port)
    app = create_app(settings)
    app.state.lctims.projects.open(root / "data" / "study" / STUDY_PROJECT)
    print(f"LCTIMSpy demo at {url_for(sock, settings.token)}", flush=True)
    make_server(app).run(sockets=[sock])


if __name__ == "__main__":
    main()
