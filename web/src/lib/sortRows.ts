// Sorting for the results grid: numbers numerically, text naturally ("Rep_2" < "Rep_10"),
// and missing values (null, NaN) always last, whichever the direction.

function compare(a: unknown, b: unknown): number {
  if (a == null || (typeof a === "number" && Number.isNaN(a))) return b == null ? 0 : 1;
  if (b == null || (typeof b === "number" && Number.isNaN(b))) return -1;
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b), undefined, { numeric: true });
}

/** Sort rows by ``sort`` (stable; missing values last either way). */
export function sortRows<T extends Record<string, unknown>>(rows: T[], sort: { id: string; desc: boolean } | null): T[] {
  if (!sort) return rows;
  const out = rows.map((r, i) => [r, i] as const);
  out.sort(([a, i], [b, j]) => {
    const va = a[sort.id];
    const vb = b[sort.id];
    const missingA = va == null || (typeof va === "number" && Number.isNaN(va));
    const missingB = vb == null || (typeof vb === "number" && Number.isNaN(vb));
    if (missingA || missingB) return missingA === missingB ? i - j : missingA ? 1 : -1;
    const c = compare(va, vb);
    return (sort.desc ? -c : c) || i - j;
  });
  return out.map(([r]) => r);
}

