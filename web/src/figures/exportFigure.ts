// Figure export: the SVG markup as a file, or a vector PDF of the same markup
// (jsPDF + svg2pdf.js, loaded only when a PDF is asked for).

import { saveBlob } from "../api/client";

export function saveSvg(markup: string, name: string): void {
  saveBlob(new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${markup}`], { type: "image/svg+xml" }), name);
}

/** jsPDF options for a page exactly ``width`` x ``height`` pt. */
export function pdfPageOptions(width: number, height: number) {
  const orientation: "landscape" | "portrait" = width >= height ? "landscape" : "portrait";
  return { orientation, unit: "pt" as const, format: [width, height] };
}

/** A PDF page the size of the figure (1 px = 1 pt), with text and paths kept as vectors. */
export async function svgToPdf(markup: string, width: number, height: number): Promise<Blob> {
  const [{ jsPDF }, { svg2pdf }] = await Promise.all([import("jspdf"), import("svg2pdf.js")]);
  const el = new DOMParser().parseFromString(markup, "image/svg+xml").documentElement as unknown as SVGSVGElement;
  // svg2pdf reads computed styles, so the element has to be in the document while it draws.
  const holder = document.createElement("div");
  holder.style.cssText = "position:fixed;left:-10000px;top:0;visibility:hidden";
  holder.appendChild(el);
  document.body.appendChild(holder);
  try {
    const doc = new jsPDF(pdfPageOptions(width, height));
    await svg2pdf(el, doc, { x: 0, y: 0, width, height });
    return doc.output("blob");
  } finally {
    holder.remove();
  }
}

export async function savePdf(markup: string, width: number, height: number, name: string): Promise<void> {
  saveBlob(await svgToPdf(markup, width, height), name);
}
