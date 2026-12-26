// Sequence -> isomers: type a peptide, find every isomeric peak of it and its Asn/Asp
// family in the project's runs, compare their MS/MS, localise the site (MS2 and CID-TIMS)
// and make journal figures. Everything it adds lives in the project and stays editable
// in the Project view.

import { Dna, FolderKanban } from "lucide-react";
import { useEffect, useState } from "react";

import { Empty } from "../../components/ui";
import { useDoc } from "../../doc/docStore";
import { newProject } from "../../doc/actions";
import { useStore } from "../../store";
import { FindCard } from "./FindCard";
import { GroupsCard } from "./GroupsCard";
import { RunsCard } from "./RunsCard";

export function IsoformsView() {
  const project = useDoc((s) => s.project);
  const loaded = useDoc((s) => s.loaded);
  const [searchIds, setSearchIds] = useState<string[] | null>(null);
  const [focusGroup, setFocusGroup] = useState<string | null>(null);

  // Forget the run choice when another project opens.
  const projectId = project?.id ?? null;
  useEffect(() => setSearchIds(null), [projectId]);

  return (
    <div className="view">
      <div className="view-head">
        <div>
          <h1>Sequence → isomers</h1>
          <p className="muted">
            Type a peptide sequence: its every isomeric peak (retention time and mobility), and the Asn/Asp family
            (deamidated, succinimide), are found in the project's runs; their MS/MS are compared, the site localised from
            MS/MS and CID-TIMS, and the result drawn as journal figures. Assignments are putative: Asp and isoAsp are not
            named without standards.
          </p>
        </div>
      </div>
      {!loaded ? null : !project ? (
        <Empty icon={<Dna size={28} />} title="No project open">
          <p className="muted">The peaks found are added to a project, where they stay editable.</p>
          <div className="row" style={{ gap: 8, justifyContent: "center" }}>
            <button className="btn btn-primary" onClick={() => void newProject("Sequence isoforms")}>New project</button>
            <button className="btn" onClick={() => useStore.getState().setView("document")}>
              <FolderKanban size={14} aria-hidden /> Open one in Project
            </button>
          </div>
        </Empty>
      ) : (
        <>
          <RunsCard project={project} searchIds={searchIds} onSearchIds={setSearchIds} />
          <FindCard project={project} searchIds={searchIds} onAdded={(ids) => setFocusGroup(ids[0] ?? null)} />
          <GroupsCard project={project} focus={focusGroup} />
        </>
      )}
    </div>
  );
}
