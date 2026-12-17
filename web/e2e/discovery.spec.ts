import { expect, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

test("untargeted discovery, candidate viewer and hand-off to the project", async ({ page }) => {
  test.setTimeout(240_000);
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  const datasets = (await (await page.request.get("/api/datasets")).json()) as { name: string; path: string }[];
  const run = datasets.find((d) => d.name.startsWith("PASEF_isomers"))!;
  const psmPath = run.path.replace(/PASEF_isomers\.d$/, "PASEF_isomers.psms.csv");

  await page.getByRole("button", { name: "Isomer discovery" }).click();
  await expect(page.getByRole("heading", { name: "Isomer discovery" })).toBeVisible();
  await expect(page.getByText("No discovery runs yet")).toBeVisible();
  await page.getByRole("combobox", { name: /^Dataset/ }).selectOption({ label: run.name });

  // The PSM export: pasted path, then a preview of what the importer found.
  await page.getByRole("button", { name: "Choose PSM file" }).click();
  await page.getByLabel("Or paste a path").fill(psmPath);
  await page.getByRole("button", { name: "Choose", exact: true }).click();
  await expect(page.getByText("12 PSMs")).toBeVisible();
  await expect(page.locator(".badge", { hasText: "peaks" })).toBeVisible();

  // A measured precision replaces the placeholder.
  await page.getByRole("button", { name: "Thresholds" }).click();
  await expect(page.getByText("placeholder 0.005")).toBeVisible();
  await page.getByLabel("Mobility precision").fill("0.003");
  await page.getByLabel("Mobility precision").press("Enter");
  await expect(page.getByText("placeholder 0.005")).toHaveCount(0);

  await page.getByRole("button", { name: "Run discovery" }).click();
  const table = page.locator("section", { hasText: "Candidates" }).locator("table.data");
  await expect(table.locator("tbody tr").first()).toBeVisible({ timeout: 200_000 });
  await expect(page.locator(".tile", { hasText: "High-confidence putative" }).locator(".tile-value")).not.toHaveText("0");
  await expect(table.getByText("IM-separated").first()).toBeVisible();
  await expect(page.locator(".tile", { hasText: "Strong data support" })).toBeVisible();
  await expect(table.locator("th", { hasText: "Data support" })).toBeVisible();
  await shot(page, "d1-discovery-run");

  // Best candidate first: open it.
  const first = table.locator("tbody tr").first();
  await expect(first.getByText("High-confidence putative")).toBeVisible();
  await first.click();
  const viewer = page.locator("section", { has: page.getByRole("heading", { name: /^Candidate \d+$/ }) });
  await expect(viewer.locator(".plot-eic .scatterlayer .trace").first()).toBeAttached();
  await expect(viewer.locator(".heatmaplayer .hm")).toHaveCount(1);
  // A/B spectra: the annotated figure when a ladder was read, else the stick mirror.
  await expect(viewer.getByRole("heading", { name: /^(MS\/MS mirror plot|Annotated MS\/MS)/ })).toBeVisible();
  // Where the isomerized residue sits, from the species' own fragments (no database search).
  await expect(viewer.getByRole("heading", { name: "Isomerized residue" })).toBeVisible();
  await expect(viewer.getByRole("heading", { name: "CID-TIMS confirmation" })).toBeVisible();
  await expect(viewer.getByRole("combobox", { name: "CID-TIMS dataset" })).toBeVisible();
  await expect(viewer.getByText("RT difference (min)")).toBeVisible();
  await expect(viewer.getByText("LC-MS signal, not molar abundance")).toBeVisible();
  // Evidence from the data alone, without the identifications.
  await expect(viewer.getByRole("heading", { name: "Data-only evidence" })).toBeVisible();
  await expect(viewer.getByRole("cell", { name: "Isotope distribution" })).toBeVisible();
  await expect(viewer.getByRole("cell", { name: /^agree \(cosine (0\.9[5-9]|1\.00)\d\)$/ })).toBeVisible();
  await expect(viewer.locator(".barlayer .trace")).toHaveCount(2);
  if (SHOTS) {
    await page.setViewportSize({ width: 1440, height: 2800 });
    await page.waitForTimeout(600);
    await viewer.screenshot({ path: `${SHOTS}/d2-candidate-viewer.png` });
    await page.setViewportSize({ width: 1440, height: 900 });
  }

  // Hand-off: the two species become an isomer pair in the open project, with this run as a
  // replicate and their peaks picked.
  await viewer.getByRole("button", { name: "Add to project" }).click();
  const tree = page.getByRole("tree", { name: "Targets" });
  await expect(tree.getByRole("treeitem").filter({ hasText: /#\d+/ })).toBeVisible();
  await expect(page.getByRole("table", { name: "Replicates" }).locator("tr.sel")).toBeVisible();
  await expect(page.locator(".plot-tiles .annotation-text").filter({ hasText: /^A / }).first()).toBeVisible();
  await expect(page.getByRole("button", { name: /^Undo Auto-pick/ })).toBeEnabled();
  // Leave the demo project as it was for the next tests.
  const undo = page.locator('[aria-label^="Undo"]').first();
  for (let i = 0; i < 6 && (await undo.isEnabled()); i++) {
    const label = await undo.getAttribute("aria-label");
    // Let the panes finish loading what is shown, so no request outlives the target it asks about.
    await expect(page.getByText("Loading…")).toHaveCount(0);
    await page.keyboard.press("Control+z");
    await expect.poll(() => undo.getAttribute("aria-label")).not.toBe(label);
  }
  await expect(undo).toBeDisabled();

  expect(errors).toEqual([]);
});
