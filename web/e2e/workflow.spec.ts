import { expect, type Locator, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

/** Fire a Plotly event on a plot, as a mouse gesture would. */
const emit = (loc: Locator, name: string, payload: object) =>
  loc.evaluate((el, [n, p]) => (el as unknown as { emit: (n: string, p: object) => void }).emit(n as string, p as object), [name, payload]);

interface Pk { id: string; molecule_id: string; rt_start: number; rt_end: number; im_start: number | null; source: string; excluded: boolean }

/** The project's peaks of one isomer (by isomer label), in replicate order. */
async function peaksOf(page: Page, label: string): Promise<Pk[]> {
  const doc = await (await page.request.get("/api/project")).json();
  const mol = doc.project.groups.flatMap((g: { molecules: { id: string; isomer_label: string }[] }) => g.molecules)
    .find((m: { isomer_label: string }) => m.isomer_label === label);
  return doc.project.replicates.flatMap((r: { id: string }) =>
    Object.entries(doc.project.peaksets as Record<string, Pk[]>)
      .filter(([k]) => k.endsWith(`|${r.id}`))
      .flatMap(([, peaks]) => peaks.filter((k) => k.molecule_id === mol.id)));
}

// From registered runs to an isomer comparison: datasets -> project -> targets ->
// picked peaks -> edited bounds, an exclusion, a 1/K0 box -> statistics and export.
test("isomer workflow in a project", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  // Without the session cookie the API refuses; opening the printed URL
  // authenticates and strips the token from the address bar.
  expect((await page.request.get("/api/datasets")).status()).toBe(401);
  await page.goto("/?token=e2e");
  await expect(page).toHaveURL(/127\.0\.0\.1:\d+\/(\?v=\w+)?$/);

  // ---- a new, empty project
  await page.getByRole("button", { name: /^Project/ }).click();
  await page.getByRole("toolbar", { name: "Project" }).getByRole("button", { name: "New", exact: true }).click();
  await page.getByRole("dialog").getByRole("textbox").fill("Workflow");
  await page.getByRole("button", { name: "Create" }).click();
  await expect(page.getByRole("toolbar", { name: "Project" })).toContainText("Workflow");

  // ---- datasets: three extracted replicates become the project's runs
  await page.getByRole("button", { name: /^Datasets/ }).click();
  await expect(page.getByRole("heading", { name: "Datasets" })).toBeVisible();
  await expect(page.getByText("Extracted", { exact: true })).toHaveCount(19); // 3 replicates + PASEF discovery run + 6 study runs + 4 diaPASEF runs + localisation DDA/CID-TIMS pair + 3 sequence-isoform runs
  await expect(page.getByText("Not extracted")).toHaveCount(1);
  for (const name of ["RH5956", "RH5957", "RH5958"]) await page.getByLabel(`Analyse ${name}`).check();
  await expect(page.getByText("3 selected · 3 ready to analyse")).toBeVisible();
  await shot(page, "1-datasets");
  await page.getByRole("button", { name: "Next: add to project" }).click();
  await expect(page.getByText("3 replicates · 1 conditions")).toBeVisible();

  // ---- targets: the isomer pair of fragment m/z 500.25, A eluting before B
  await page.getByRole("button", { name: "Add targets" }).first().click();
  await page.getByLabel("Format").selectOption("csv");
  await page.getByRole("spinbutton", { name: "Isotopes" }).fill("1");
  await page.getByLabel("Targets to add").fill("name,mz,charge,group,isomer_label,rt\nA,500.25,1,frag,A,0.40\nB,500.25,1,frag,B,0.80");
  await expect(page.getByText("1 groups · 2 precursors")).toBeVisible();
  await page.getByRole("button", { name: "Add 1" }).click();
  const tree = page.getByRole("tree", { name: "Targets" });
  await expect(tree.getByRole("treeitem").filter({ hasText: "frag2 isomers" })).toBeVisible();

  // ---- pick peaks: one band per isomer per replicate, where the isomers elute
  await page.getByRole("button", { name: "Pick peaks" }).click();
  const tiles = page.locator(".plot-tiles");
  await expect(tiles.locator(".annotation-text").filter({ hasText: /^B \d/ })).toHaveCount(3, { timeout: 45_000 });
  const a = await peaksOf(page, "A");
  const b = await peaksOf(page, "B");
  expect(a).toHaveLength(3);
  for (const k of a) expect((k.rt_start + k.rt_end) / 2).toBeGreaterThan(0.3), expect((k.rt_start + k.rt_end) / 2).toBeLessThan(0.5);
  for (const k of b) expect((k.rt_start + k.rt_end) / 2).toBeGreaterThan(0.7), expect((k.rt_start + k.rt_end) / 2).toBeLessThan(0.9);
  await shot(page, "2-picked");

  // ---- statistics: the pair is separated in RT (and B is more mobile)
  const isoTab = page.locator(".dv-tab").filter({ hasText: "Isomers" });
  await isoTab.click();
  const pairs = page.getByRole("table", { name: "Isomer pairs" });
  await expect(pairs.locator("tbody tr")).toHaveCount(1);
  await expect(pairs.locator("tbody tr").first()).toContainText(/RT and 1\/K0|RT/);
  await expect(pairs.locator("tbody tr td").nth(3)).toHaveText("3");

  // ---- dragging a band edge (what Plotly emits) moves that bound; the peak becomes manual
  const shapes = await tiles.evaluate((el) => (el as unknown as { layout: { shapes: { x0: number; x1: number }[] } }).layout.shapes.map((s) => [s.x0, s.x1]));
  const idx = shapes.findIndex(([x0, x1]) => Math.abs(x0 - a[0].rt_start) < 1e-6 && Math.abs(x1 - a[0].rt_end) < 1e-6);
  expect(idx).toBeGreaterThanOrEqual(0);
  const newEnd = Math.round((a[0].rt_end + 0.03) * 1000) / 1000;
  await emit(tiles, "plotly_relayout", { [`shapes[${idx}].x1`]: newEnd });
  const bar = page.getByRole("toolbar", { name: "Selected peak" });
  await expect(bar).toContainText(newEnd.toFixed(3));
  await expect(bar).toContainText("manual");
  await expect.poll(async () => (await peaksOf(page, "A"))[0].rt_end).toBeCloseTo(newEnd, 4);
  // Undo puts it back, auto-picked; redo moves it again.
  await page.keyboard.press("Control+z");
  await expect.poll(async () => (await peaksOf(page, "A"))[0].source).toBe("auto");
  await page.keyboard.press("Control+y");
  await expect.poll(async () => (await peaksOf(page, "A"))[0].rt_end).toBeCloseTo(newEnd, 4);

  // ---- leaving a peak out of the statistics
  await bar.getByRole("button", { name: "Exclude" }).click();
  await expect(tiles.locator(".annotation-text").filter({ hasText: "excluded" })).toHaveCount(1);
  await expect(pairs.locator("tbody tr td").nth(3)).toHaveText("2");
  await bar.getByRole("button", { name: "Include" }).click();
  await expect(pairs.locator("tbody tr td").nth(3)).toHaveText("3");

  // ---- "Set peak": dragging across a tile sets the selected isomer's bounds there
  await tree.getByRole("treeitem").filter({ hasText: /^B/ }).first().click();
  const tilesPane = page.locator(".pane").filter({ has: tiles });
  await tilesPane.getByRole("button", { name: "Set peak" }).click();
  await emit(tiles, "plotly_selected", { range: { x2: [0.72, 0.9], y2: [0, 1] }, points: [] });
  await expect.poll(async () => (await peaksOf(page, "B"))[1].rt_start).toBeCloseTo(0.72, 4);
  await tilesPane.getByRole("button", { name: "Zoom" }).click();

  // ---- a 1/K0 box from the mobilogram
  const mob = page.locator(".plot-mobilogram");
  await expect(mob.locator(".scatterlayer .trace").first()).toBeVisible();
  const mobPane = page.locator(".pane").filter({ has: mob });
  await mobPane.getByRole("button", { name: "Set B box" }).click();
  await emit(mob, "plotly_selected", { range: { x: [0.9, 1.2] }, points: [] });
  await expect.poll(async () => (await peaksOf(page, "B")).some((k) => k.im_start != null)).toBe(true);
  await expect(mobPane.getByRole("button", { name: "Clear box" })).toBeEnabled();

  // ---- replicate comparison with CV% per condition
  await page.locator(".dv-tab").filter({ hasText: "Replicate comparison" }).click();
  const summary = page.getByRole("table", { name: "Replicate summary" });
  await expect(summary.locator("tbody tr")).toHaveCount(2);
  await expect(summary.locator("tbody tr").first().locator("td").nth(2)).toHaveText("3");
  await shot(page, "3-edited");

  // ---- export: check the response the button fetches. (Waiting on Edge's download
  // event leaves state behind that errors in Playwright's worker teardown.)
  await isoTab.click();
  const exportResponse = page.waitForResponse((r) => r.url().endsWith("/api/results/export"));
  await page.getByRole("button", { name: "CSV" }).last().click();
  const r = await exportResponse;
  expect(r.status()).toBe(200);
  expect(r.headers()["content-disposition"]).toContain("isomers.csv");

  expect(errors).toEqual([]);
});
