// Figure export: the SVG markup as a file, or a vector PDF of the same markup
// (jsPDF + svg2pdf.js, loaded only when a PDF is asked for).

import { saveBlob } from "../api/client";
import { pdfSegments } from "./journal/scene";

const SVG_NS = "http://www.w3.org/2000/svg";

export function saveSvg(markup: string, name: string): void {
  saveBlob(new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${markup}`], { type: "image/svg+xml" }), name);
}

/** jsPDF options for a page exactly ``width`` x ``height`` pt. */
export function pdfPageOptions(width: number, height: number) {
  const orientation: "landscape" | "portrait" = width >= height ? "landscape" : "portrait";
  return { orientation, unit: "pt" as const, format: [width, height] };
}

/**
 * Make an SVG's drawn text settable in the PDF's built-in fonts: jsPDF's Helvetica only
 * encodes Latin-1, and one character outside it (–, Δ, ≥ ...) garbles the whole line. Text
 * is cut into Helvetica and Symbol pieces (``pdfSegments``); characters neither font has
 * get a stand-in. ``<title>`` tooltips and other non-drawn text are left alone.
 */
export function pdfSafeText(root: Element): void {
  const doc = root.ownerDocument;
  const nodes: Text[] = [];
  const walker = doc.createTreeWalker(root, 4 /* NodeFilter.SHOW_TEXT */);
  while (walker.nextNode()) {
    const node = walker.currentNode as Text;
    const parent = node.parentNode as Element | null;
    if (parent && (parent.localName === "text" || parent.localName === "tspan") && /[^\u0000-\u00ff]/.test(node.data)) nodes.push(node);
  }
  for (const node of nodes) {
    const frag = doc.createDocumentFragment();
    for (const g of pdfSegments(node.data)) {
      if (!g.symbol) {
        frag.appendChild(doc.createTextNode(g.s));
        continue;
      }
      // svg2pdf only finds jsPDF's Symbol font by its lowercase name, in normal style.
      const span = doc.createElementNS(SVG_NS, "tspan");
      span.setAttribute("font-family", "symbol");
      span.setAttribute("font-style", "normal");
      span.setAttribute("font-weight", "normal");
      span.textContent = g.s;
      frag.appendChild(span);
    }
    node.replaceWith(frag);
  }
}

/** A PDF page the size of the figure (1 px = 1 pt), with text and paths kept as vectors. */
export async function svgToPdf(markup: string, width: number, height: number): Promise<Blob> {
  const [{ jsPDF }, { svg2pdf }] = await Promise.all([import("jspdf"), import("svg2pdf.js")]);
  const el = new DOMParser().parseFromString(markup, "image/svg+xml").documentElement as unknown as SVGSVGElement;
  pdfSafeText(el);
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
