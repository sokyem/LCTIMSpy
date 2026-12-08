import { expect, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

// The demo server opens a project: two isoAsp/Asp pairs at 2+ and 3+ in 3 Control
// and 3 Stressed runs (one pair separated in RT, one only in 1/K0).
test("project view: tree, tiles, pick peaks, results, undo, add targets, save", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  await page.getByRole("button", { name: /^Project/ }).click();

  const tree = page.getByRole("tree", { name: "Targets" });
  await expect(tree.getByRole("treeitem").first()).toContainText("VYPDGAGVK");
  await expect(tree.getByRole("treeitem")).toHaveCount(14); // 2 groups, 4 isomers, 8 precursors
  const tiles = page.locator(".plot-tiles");
  await expect(tiles.locator(".scatterlayer .trace")).toHaveCount(18); // 6 replicates x M, M+1, M+2
  await expect(page.getByText("6 replicates · 2 conditions")).toBeVisible();

  const grid = page.getByRole("grid", { name: "Results" });
  const area = (row: number) => grid.locator(".grid-row").nth(row).getByRole("gridcell").nth(5);
  await expect(area(0)).toHaveText("–");

  // ---- auto-pick + integration in a worker; results flow into the grid, tree and tiles
  await page.getByRole("button", { name: "Pick peaks" }).click();
  await expect(area(0)).not.toHaveText("–", { timeout: 45_000 });
  await expect(page.locator(".tree-dot-all")).toHaveCount(8);
  await expect(tiles.locator(".annotation-text").filter({ hasText: /^isoAsp/ })).toHaveCount(6);
  await shot(page, "doc-1-picked");

  // ---- keyboard: the tree drives every pane
  await tree.getByRole("treeitem").filter({ hasText: "HLVDEPQNLIK2 isomers" }).click();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("tabpanel", { name: "Chromatograms" }).locator(".pane-title")).toHaveText("HLVDEPQNLIK · 653.3617 2+");
  await page.keyboard.press("ArrowRight");
  await expect(tree.getByRole("treeitem", { name: /M\+2/ })).toBeVisible();
  await page.keyboard.press("Alt+ArrowRight");
  await expect(page.getByRole("table", { name: "Replicates" }).locator("tr.sel")).toContainText("Cont_2");

  // Clicking a results row selects its precursor and replicate.
  await page.getByRole("checkbox", { name: "Selected target only" }).check();
  await expect(grid.locator(".grid-row")).toHaveCount(6);
  await grid.locator(".grid-row").nth(4).click();
  await expect(page.getByRole("table", { name: "Replicates" }).locator("tr.sel")).toContainText("Stre_2");

  // ---- undo / redo of the auto-pick
  await page.keyboard.press("Control+z");
  await expect(page.getByRole("button", { name: "Redo Auto-pick peaks (24)" })).toBeEnabled();
  await expect(area(0)).toHaveText("–");
  await page.keyboard.press("Control+y");
  await expect(area(0)).not.toHaveText("–");

  // ---- the table by replicate
  await page.getByRole("checkbox", { name: "Selected target only" }).uncheck();
  await page.getByRole("button", { name: "By replicate" }).click();
  await expect(grid.getByRole("columnheader", { name: "Stre_3" })).toBeVisible();
  await expect(grid.locator(".grid-row")).toHaveCount(8);

  // ---- add targets with a preview; bad lines are reported, not added
  await page.getByRole("button", { name: "Add targets" }).first().click();
  await page.getByLabel("Targets to add").fill("GLDVSDLK | GLD[isoAsp]VSDLK\nPEPTIDX");
  await expect(page.getByText("1 line(s) will be skipped")).toBeVisible();
  await expect(page.getByText("1 groups · 4 precursors")).toBeVisible();
  await page.getByRole("button", { name: "Add 1" }).click();
  await expect(tree.getByRole("treeitem").filter({ hasText: "GLDVSDLK2 isomers" })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Undo Add targets/ })).toBeEnabled();

  // ---- save (Ctrl+S) clears the unsaved mark
  await expect(page.getByLabel("unsaved changes")).toBeVisible();
  await page.keyboard.press("Control+s");
  await expect(page.getByLabel("unsaved changes")).toHaveCount(0);

  // ---- the layout is kept across reloads
  await page.reload();
  await page.getByRole("button", { name: /^Project/ }).click();
  await expect(page.locator(".dv-tab").filter({ hasText: "Results" })).toBeVisible();
  await shot(page, "doc-2-after-reload");

  expect(errors).toEqual([]);
});
