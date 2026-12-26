import { expect, type Locator, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string, part?: Locator) {
  if (!SHOTS) return;
  if (part) {
    await page.setViewportSize({ width: 1440, height: 2600 });
    await part.screenshot({ path: `${SHOTS}/${name}.png` });
    await page.setViewportSize({ width: 1440, height: 900 });
  }
  else await page.screenshot({ path: `${SHOTS}/${name}.png` });
}

/** Keep every Blob the page turns into a download link, so exports can be inspected. */
async function captureBlobs(page: Page) {
  await page.evaluate(() => {
    const w = window as unknown as { __blobs: Blob[] };
    w.__blobs = [];
    const orig = URL.createObjectURL.bind(URL);
    URL.createObjectURL = (b: Blob | MediaSource) => {
      if (b instanceof Blob) w.__blobs.push(b);
      return orig(b);
    };
  });
}

async function lastBlob(page: Page, type: string): Promise<{ type: string; size: number; head: number[]; text: string }> {
  return page.evaluate(async (type) => {
    const blobs = (window as unknown as { __blobs: Blob[] }).__blobs.filter((b) => b.type === type);
    const b = blobs[blobs.length - 1];
    const bytes = new Uint8Array(await b.arrayBuffer());
    return { type: b.type, size: b.size, head: [...bytes.slice(0, 16)], text: new TextDecoder("latin1").decode(bytes.slice(0, 200_000)) };
  }, type);
}

/** Blobs of one MIME type (the PDF writer makes blobs of its own on the way). */
async function blobCount(page: Page, type: string): Promise<number> {
  return page.evaluate((type) => (window as unknown as { __blobs: Blob[] }).__blobs.filter((b) => b.type === type).length, type);
}

const MIME: Record<string, string> = { pdf: "application/pdf", tiff: "image/tiff", source: "application/zip", csv: "text/csv" };

const mediaBoxWidthMm = (pdf: string) => {
  const m = pdf.match(/\/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]/);
  return m ? (Number(m[1]) * 25.4) / 72 : NaN;
};

// The demo's VYPNGAGVDK family in two DDA-PASEF runs (a co-eluting epimer pair, isoAsp and
// Asp at N4, a succinimide) and a CID-TIMS run of the same sample. Synthetic data shows the
// workflow works, not the chemistry.
test("sequence -> isomers: peaks, MS/MS sites, CID-TIMS and a journal figure", async ({ page }) => {
  test.setTimeout(420_000);
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  await captureBlobs(page);
  expect((await page.request.post("/api/project/new", { data: { name: "Isoforms e2e" } })).ok()).toBe(true);
  await page.getByRole("button", { name: "Sequence → isomers" }).click();
  await expect(page.getByRole("heading", { name: "Sequence → isomers" })).toBeVisible();

  // 1 · Runs: add both DDA runs, pair the CID-TIMS run with the first.
  const runs = page.locator("section", { has: page.getByRole("heading", { name: "1 · Runs" }) });
  await expect(runs.getByText("No runs in the project yet")).toBeVisible();
  for (const name of ["Isoforms_1", "Isoforms_2"]) {
    await runs.getByRole("combobox", { name: /^Add a run to the project/ }).selectOption({ label: name });
    await runs.getByRole("button", { name: "Add run" }).click();
    await expect(runs.getByRole("checkbox", { name: `Search ${name}` })).toBeChecked();
  }
  const cid = runs.getByRole("combobox", { name: "CID-TIMS run of Isoforms_1" });
  await expect(cid.locator("option", { hasText: /^Isoforms_1$/ })).toHaveCount(0);
  await cid.selectOption({ label: "Isoforms_CID" });
  await expect(cid).toHaveValue(/.+/);

  // 2 · Sequences: the family's peaks in both runs.
  const find = page.locator("section", { has: page.getByRole("heading", { name: "2 · Sequences" }) });
  await find.getByRole("textbox", { name: /Peptide sequences/ }).fill("VYPNGAGVDK 2+ 3+");
  await find.getByRole("button", { name: "Find peaks" }).click();
  const found = find.getByLabel("Peaks found");
  await expect(found).toBeVisible({ timeout: 240_000 });
  await expect(found.getByRole("table", { name: "Peaks of native (as typed)" }).locator("tbody tr")).toHaveCount(2);
  await expect(found.getByRole("table", { name: "Peaks of deamidated (+0.984 Da)" }).locator("tbody tr")).toHaveCount(2);
  await shot(page, "s5-preview", find);
  await find.getByRole("button", { name: /^Add \d+ peaks? to the project$/ }).click();

  // 3 · Isomers: analyse MS/MS and sites (with the CID-TIMS run).
  const iso = page.locator("section", { has: page.getByRole("heading", { name: "3 · Isomers" }) });
  const table = iso.getByRole("table", { name: "Sequence isomer groups" });
  await expect(table.locator("tbody tr", { hasText: "deamidated" })).toBeVisible();
  await expect(table.locator(".badge", { hasText: "not analysed" }).first()).toBeVisible();
  await iso.getByRole("button", { name: "Analyse MS/MS and sites" }).click();
  await expect(table.locator(".badge", { hasText: "current" }).first()).toBeVisible({ timeout: 300_000 });

  // The deamidated pair: the shift sits at N4; the isomer site is localised; CID-TIMS agrees.
  await table.locator("tbody tr", { hasText: "deamidated" }).click();
  const report = page.locator("section", { has: page.getByRole("heading", { name: /deamidated \(\+0\.984 Da\)$/ }) });
  await expect(report.getByRole("table", { name: "Peaks" }).locator("tbody tr")).toHaveCount(2);
  await expect(report.getByRole("table", { name: "Peaks" })).toContainText("N4");
  await expect(report.getByRole("heading", { name: "P2 vs P1" })).toBeVisible();
  await expect(report.getByText("Most likely in")).toBeVisible();
  await expect(report.locator(".badge", { hasText: "CID-TIMS supports" })).toBeVisible();
  // The report CSV: a row per peak, with the sites and the CID-TIMS verdict.
  await iso.getByRole("button", { name: "Report CSV" }).click();
  await expect.poll(() => blobCount(page, MIME.csv), { timeout: 30_000 }).toBe(1);
  const csv = (await lastBlob(page, MIME.csv)).text;
  expect(csv.split("\n")[0]).toContain("isomer_site");
  expect(csv).toContain("supports");
  expect(csv).toContain("putative");
  await shot(page, "s5-groups", iso);
  await shot(page, "s5-report", report);

  // 4 · Figure: default panels at double column, true-size preview, exports.
  const fig = page.locator("section", { has: page.getByRole("heading", { name: "4 · Figure" }) });
  const preview = fig.getByRole("img", { name: /Figure preview, \d+ panels/ });
  await expect(preview).toBeVisible({ timeout: 60_000 });
  await expect(preview.locator("svg text", { hasText: /^[a-f]$/ }).first()).toBeAttached();
  await expect(fig.getByRole("checkbox", { name: "CID-TIMS Δ1/K0 per fragment" })).toBeChecked();
  await expect(fig.getByText("Breaks a journal rule")).toHaveCount(0);
  await shot(page, "s5-figure", fig);

  const exportAs = async (format: string) => {
    const n = await blobCount(page, MIME[format]);
    await fig.getByRole("combobox", { name: "Export format" }).selectOption(format);
    await fig.getByRole("button", { name: "Export figure" }).click();
    await expect.poll(() => blobCount(page, MIME[format]), { timeout: 60_000 }).toBe(n + 1);
    return lastBlob(page, MIME[format]);
  };
  const pdf = await exportAs("pdf");
  expect(mediaBoxWidthMm(pdf.text)).toBeCloseTo(183, 1);
  const tiff = await exportAs("tiff");
  expect(tiff.head.slice(0, 4)).toEqual([0x49, 0x49, 42, 0]);
  const src = await exportAs("source");
  expect(src.head.slice(0, 2)).toEqual([0x50, 0x4b]);
  expect(src.text).toContain("README.txt");

  // Single column: same panels restacked, an 89 mm page.
  await fig.getByRole("combobox", { name: "Figure width" }).selectOption("single");
  await expect(fig.getByText(/^89 × \d+ mm$/)).toBeVisible();
  await expect(fig.getByText("Breaks a journal rule")).toHaveCount(0);
  const narrow = await exportAs("pdf");
  expect(mediaBoxWidthMm(narrow.text)).toBeCloseTo(89, 1);

  // One panel on its own.
  const n = await blobCount(page, MIME.pdf);
  await fig.getByRole("button", { name: "Annotated MS/MS (mirror)" }).click();
  await expect.poll(() => blobCount(page, MIME.pdf), { timeout: 60_000 }).toBe(n + 1);
  expect(mediaBoxWidthMm((await lastBlob(page, MIME.pdf)).text)).toBeCloseTo(89, 1);

  // Open in project: the group is selected in the document view.
  await report.getByRole("button", { name: "Open in project" }).click();
  await expect(page.getByRole("button", { name: /^Project/ })).toHaveAttribute("aria-current", "page");

  expect(errors).toEqual([]);
});
