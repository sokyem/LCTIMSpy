import { Loader2 } from "lucide-react";
import { useState } from "react";

import { api, ApiError } from "../../api/client";
import { Modal } from "../../components/Modal";
import { Banner, Segmented } from "../../components/ui";
import { useDoc } from "../../doc/docStore";
import { type FragmentRequest, type FragmentScope, ION_TYPES, type IonType, scopePrecursors } from "../../doc/fragments";
import { displayPrecursor, precursorLabel } from "../../doc/tree";
import type { EditResponse } from "../../doc/types";
import { useStore } from "../../store";

const LOSSES = ["H2O", "NH3"] as const;

const numOrNull = (s: string): number | null => (s.trim() === "" || !Number.isFinite(Number(s)) ? null : Number(s));

/**
 * Add fragment-ion transitions to peptide precursors: MS2 (read from diaPASEF /
 * prm-PASEF isolation windows) or MS1 (CID-TIMS, fragmented before the TIMS).
 */
export function FragmentsDialog({ onClose }: { onClose: () => void }) {
  const project = useDoc((s) => s.project);
  const nodeId = useDoc((s) => s.selection.nodeId);
  const applyResponse = useDoc((s) => s.applyResponse);
  const shown = project ? displayPrecursor(project, nodeId) : null;
  const multi = (shown?.group.molecules.length ?? 0) > 1;

  const [scope, setScope] = useState<FragmentScope>(multi ? "charge" : "precursor");
  const [level, setLevel] = useState<"ms2" | "ms1">("ms2");
  const [ions, setIons] = useState<IonType[]>(["b", "y"]);
  const [charges, setCharges] = useState<number[]>([1]);
  const [losses, setLosses] = useState<("H2O" | "NH3")[]>([]);
  const [minOrdinal, setMinOrdinal] = useState(2);
  const [mzMin, setMzMin] = useState("");
  const [mzMax, setMzMax] = useState("");
  const [above, setAbove] = useState(false);
  const [replace, setReplace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!project || !shown) return null;
  const ids = scopePrecursors(project, nodeId, scope);
  const toggle = <T,>(list: T[], v: T): T[] => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);
  const scopeLabel = (s: FragmentScope) =>
    s === "precursor" ? `This precursor (${precursorLabel(shown.precursor)})`
      : s === "charge" ? `${shown.precursor.charge}+ of every isomer`
        : "Every precursor of the group";

  const submit = async () => {
    setBusy(true);
    setError(null);
    const body: FragmentRequest = {
      precursor_ids: ids, ion_types: ions, charges, losses, level, min_ordinal: minOrdinal,
      mz_min: numOrNull(mzMin), mz_max: numOrNull(mzMax), above_precursor: above, replace,
    };
    try {
      const r = await api.post<EditResponse & { added: number }>("/project/fragments", { ...body, base_rev: useDoc.getState().status.rev });
      applyResponse(r);
      useStore.getState().notify(r.added ? "ok" : "err",
        r.added ? `Added ${r.added} ${level.toUpperCase()} fragment transition${r.added === 1 ? "" : "s"}` : "No new fragment ions in that range");
      onClose();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      if (e instanceof ApiError && e.status === 409) void useDoc.getState().load();
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal title="Add fragment transitions" onClose={onClose}
           footer={<>
             <span className="faint" style={{ marginRight: "auto" }}>{ids.length} precursor{ids.length === 1 ? "" : "s"}</span>
             <button className="btn" onClick={onClose}>Cancel</button>
             <button className="btn btn-primary" disabled={busy || !ids.length || !ions.length || !charges.length}
                     onClick={() => void submit()}>
               {busy && <Loader2 size={14} className="spin" aria-hidden />} Add fragments
             </button>
           </>}>
      <div className="stack modal-pad">
        {shown.molecule?.kind !== "peptide" && !ids.length && (
          <Banner kind="warn" title="Fragments need a peptide">Select a peptide precursor in the Targets pane.</Banner>
        )}
        <fieldset className="frag-scope" aria-label="Precursors">
          {(["precursor", "charge", "group"] as const).filter((s) => multi || s !== "charge").map((s) => (
            <label key={s} className="check">
              <input type="radio" name="frag-scope" checked={scope === s} onChange={() => setScope(s)} /> {scopeLabel(s)}
            </label>
          ))}
        </fieldset>
        <div className="row wrap" style={{ gap: 12 }}>
          <Segmented label="Read from" value={level} onChange={setLevel}
                     options={[{ value: "ms2", label: "MS2 windows" }, { value: "ms1", label: "MS1 (CID-TIMS)" }]} />
        </div>
        <div className="row wrap" style={{ gap: 12 }}>
          <span className="field-inline" role="group" aria-label="Ion types">Ions
            {ION_TYPES.map((t) => (
              <button key={t} className="btn btn-sm chip" aria-pressed={ions.includes(t)} onClick={() => setIons(toggle(ions, t))}>{t}</button>
            ))}
          </span>
          <span className="field-inline" role="group" aria-label="Fragment charges">Charges
            {[1, 2, 3].map((z) => (
              <button key={z} className="btn btn-sm chip" aria-pressed={charges.includes(z)} onClick={() => setCharges(toggle(charges, z))}>{z}+</button>
            ))}
          </span>
          <span className="field-inline" role="group" aria-label="Neutral losses">Losses
            {LOSSES.map((l) => (
              <button key={l} className="btn btn-sm chip" aria-pressed={losses.includes(l)} onClick={() => setLosses(toggle(losses, l))}>−{l}</button>
            ))}
          </span>
        </div>
        <div className="row wrap" style={{ gap: 12 }}>
          <label className="field-inline">From ion
            <input className="input input-sm num" type="number" min={1} max={20} style={{ width: 56 }} value={minOrdinal}
                   onChange={(e) => setMinOrdinal(Math.max(1, Math.min(20, Number(e.target.value) || 1)))} />
          </label>
          <label className="field-inline">m/z from
            <input className="input input-sm num" style={{ width: 72 }} value={mzMin} placeholder="any" onChange={(e) => setMzMin(e.target.value)} />
          </label>
          <label className="field-inline">to
            <input className="input input-sm num" style={{ width: 72 }} value={mzMax} placeholder="any" onChange={(e) => setMzMax(e.target.value)} />
          </label>
          <label className="check" title="Fragments above the precursor m/z have fewer interferences in a wide isolation window">
            <input type="checkbox" checked={above} onChange={(e) => setAbove(e.target.checked)} /> Only above the precursor m/z
          </label>
        </div>
        <label className="check">
          <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} />
          Replace the {level.toUpperCase()} fragments these precursors have
        </label>
        <span className="faint">
          {level === "ms2"
            ? "MS2 fragments are read from the diaPASEF / prm-PASEF window that isolates the precursor at its 1/K0, and integrated within each peak's bounds. Runs need extracting with their MS2 windows (automatic for such runs)."
            : "MS1 fragments are CID-TIMS (in-source) fragments, formed before the TIMS: read from the MS1 frames like isotopes, each at its own 1/K0."}
          {" "}Ions above the precursor's charge are left out; ions already present are skipped.
        </span>
        {error && <Banner kind="err" title="Could not add the fragments">{error}</Banner>}
      </div>
    </Modal>
  );
}
