// Journal figure export in the browser: vector PDF/SVG at the exact physical size,
// 600-dpi PNG and TIFF rasters, and the source-data ZIP. Every export first runs the
// style check and refuses a figure that breaks a journal rule.

import { saveBlob } from "../../api/client";
import { svgToPdf } from "../exportFigure";
import type { Figure } from "./compose";
import { encodeTiff, pngSetDpi, safeName, sourceDataFiles, zipStore } from "./encode";
import { toSvg } from "./scene";

export type JournalFormat = "pdf" | "svg" | "png" | "tiff" | "source";

export const FORMATS: { id: JournalFormat; name: string }[] = [
  { id: "pdf", name: "PDF (vector)" },
  { id: "svg", name: "SVG (vector)" },
  { id: "tiff", name: "TIFF, 600 dpi" },
  { id: "png", name: "PNG, 600 dpi" },
  { id: "source", name: "Source data (ZIP of CSV)" },
];

export const RASTER_DPI = 600;

export class StyleError extends Error {
  constructor(public issues: string[]) {
    super(`The figure breaks journal rules: ${issues.join("; ")}`);
  }
}

/** Pixel size of a figure rendered at ``dpi``. */
export function rasterSize(fig: Figure, dpi = RASTER_DPI): [number, number] {
  return [Math.round((fig.width / 72) * dpi), Math.round((fig.height / 72) * dpi)];
}

async function rasterize(fig: Figure, dpi: number): Promise<HTMLCanvasElement> {
  const [w, h] = rasterSize(fig, dpi);
  const url = URL.createObjectURL(new Blob([toSvg(fig, "raster")], { type: "image/svg+xml" }));
  try {
    const img = new Image();
    img.decoding = "sync";
    await new Promise<void>((ok, fail) => {
      img.onload = () => ok();
      img.onerror = () => fail(new Error("could not render the figure"));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("no canvas to render on");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function figureBlob(fig: Figure, format: JournalFormat, title = "figure"): Promise<Blob> {
  if (format !== "source" && fig.issues.length) throw new StyleError(fig.issues.map((i) => i.message));
  switch (format) {
    case "svg":
      return new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${toSvg(fig, "svg")}`], { type: "image/svg+xml" });
    case "pdf":
      return svgToPdf(toSvg(fig, "pdf"), fig.width, fig.height);
    case "png": {
      const canvas = await rasterize(fig, RASTER_DPI);
      const blob = await new Promise<Blob | null>((ok) => canvas.toBlob(ok, "image/png"));
      if (!blob) throw new Error("could not encode the PNG");
      const png = pngSetDpi(new Uint8Array(await blob.arrayBuffer()), RASTER_DPI);
      return new Blob([png], { type: "image/png" });
    }
    case "tiff": {
      const canvas = await rasterize(fig, RASTER_DPI);
      const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
      return new Blob([encodeTiff(data, canvas.width, canvas.height, RASTER_DPI)], { type: "image/tiff" });
    }
    case "source":
      return new Blob([zipStore(sourceDataFiles(fig, title), new Date())], { type: "application/zip" });
  }
}

export const EXTENSIONS: Record<JournalFormat, string> = { pdf: "pdf", svg: "svg", png: "png", tiff: "tif", source: "zip" };

export async function saveFigure(fig: Figure, format: JournalFormat, title: string): Promise<void> {
  const base = safeName(title);
  saveBlob(await figureBlob(fig, format, title), `${base}${format === "source" ? "_source_data" : ""}.${EXTENSIONS[format]}`);
}
