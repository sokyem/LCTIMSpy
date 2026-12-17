// Small-multiple layout: one Plotly figure holds a grid of tiles (one per
// replicate), each its own subplot. Domains are computed here so the figure
// can be given a fixed pixel height per row and scroll inside its pane.

export interface TileGrid {
  cols: number;
  rows: number;
  /** Figure height in px. */
  height: number;
  tiles: { x: [number, number]; y: [number, number]; titleY: number }[];
}

/** Columns for a pane ``width`` px wide: tiles at least ``minWidth`` px. */
export function tileColumns(width: number, n: number, minWidth = 300, max = 6): number {
  const fit = Math.max(1, Math.floor(width / minWidth));
  return Math.max(1, Math.min(n, fit, max));
}

/**
 * ``n`` tiles in ``cols`` columns. Each row is ``rowPx`` tall, of which
 * ``titlePx`` is the tile's title band and ``gapPx`` the space for its x ticks.
 */
export function tileGrid(n: number, cols: number, rowPx = 190, titlePx = 22, gapPx = 30, padPx = 8): TileGrid {
  const rows = Math.max(1, Math.ceil(n / cols));
  const height = rows * rowPx + padPx;
  const xGap = 0.035;
  const tiles = [];
  for (let i = 0; i < n; i++) {
    const c = i % cols;
    const r = Math.floor(i / cols);
    const top = height - padPx - r * rowPx;        // px from the bottom
    const plotTop = top - titlePx;
    const plotBottom = top - rowPx + gapPx;
    tiles.push({
      x: [c / cols + (c ? xGap / 2 : 0), (c + 1) / cols - (c < cols - 1 ? xGap / 2 : 0)] as [number, number],
      y: [plotBottom / height, plotTop / height] as [number, number],
      titleY: (top - 4) / height,
    });
  }
  return { cols, rows, height, tiles };
}

/** Plotly axis names of tile ``i`` (0-based): x, x2, x3... */
export const axisSuffix = (i: number) => (i === 0 ? "" : String(i + 1));

/** Area-style numbers: 3 significant digits with an SI suffix (1.23M). */
export function fmtSI(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  const units: [number, string][] = [[1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"]];
  for (const [f, u] of units) if (a >= f) return `${(v / f).toPrecision(3)}${u}`;
  return a >= 100 ? v.toFixed(0) : v.toPrecision(3);
}
