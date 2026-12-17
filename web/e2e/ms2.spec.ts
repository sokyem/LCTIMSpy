import { expect, type Page, test } from "@playwright/test";

const H = { "X-LCTIMS-Token": "e2e", "Content-Type": "application/json" };

/** Open the project next to the run ``run`` (the demo server's folders), through the API. */
async function openProject(page: Page, run: string, file: string) {
  await page.evaluate(async ({ run, file, H }) => {
    const ds = await fetch("/api/datasets", { headers: H }).then((r) => r.json());
    const d = ds.find((x: { name: string }) => x.name === run);
    const sep = d.path.includes("\\") ? "\\" : "/";
    const path = d.path.slice(0, d.path.lastIndexOf(sep)) + sep + file;
    const r = await fetch("/api/project/open", { method: "POST", headers: H, body: JSON.stringify({ path }) });
    if (!r.ok) throw new Error(`open ${path}: ${r.status}`);
  }, { run, file, H });
}

// The diaPASEF demo: each precursor's y ions are MS2 transitions, read from the
// isolation window that holds it.
test("diaPASEF: MS2 fragment chromatograms per window, and adding fragments with undo", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  await openProject(page, "DIA_Cont_1", "demo_dia.lctims");
  try {
    await page.reload();
    await page.getByRole("button", { name: /^Project/ }).click();
    await expect(page.getByText("Demo isoAsp study (diaPASEF)")).toBeVisible();
    await page.getByRole("button", { name: "Pick peaks", exact: true }).click();
    await expect(page.locator(".tree-dot-all").first()).toBeVisible({ timeout: 45_000 });

    const tree = page.getByRole("tree", { name: "Targets" });
    await tree.getByRole("treeitem").filter({ hasText: /^VYPDGAGVK/ }).first().click();
    await page.locator(".dv-tab").filter({ hasText: "Chromatograms" }).click();
    const pane = page.getByRole("tabpanel", { name: "Chromatograms" });
    const plot = pane.locator(".plot-tiles");
    await expect(plot).toContainText("M+1");

    // ---- MS2: the fragments, each replicate's in its isolation window
    const ms2 = page.waitForResponse((r) => r.url().includes("/chromatograms") && r.request().postDataJSON().level === "ms2");
    await pane.getByRole("group", { name: "Transitions shown" }).getByRole("button", { name: "MS2", exact: true }).click();
    expect((await ms2).status()).toBe(200);
    await expect(plot).toContainText("DIA 455.2 ±7.5");
    await expect(plot).toContainText("y6+");
    await expect(plot).not.toContainText("M+1");

    // ---- add b and y ions to both isomers' 2+ precursors; one undo step takes them away
    await pane.getByRole("button", { name: /Fragments/ }).click();
    const dialog = page.getByRole("dialog", { name: "Add fragment transitions" });
    await expect(dialog.getByRole("radio", { name: "2+ of every isomer" })).toBeChecked();
    await expect(dialog).toContainText("2 precursors");
    await dialog.getByRole("button", { name: "Add fragments" }).click();
    await expect(page.getByText(/Added \d+ MS2 fragment transitions/)).toBeVisible();
    await expect(plot).toContainText("b4+");
    await page.getByRole("button", { name: "Expand all" }).click();
    await expect(tree.locator(".tree-badge").filter({ hasText: "MS2" }).first()).toBeVisible();

    await page.keyboard.press("Control+z");
    await expect(plot).not.toContainText("b4+");
    await expect(plot).toContainText("y6+");
    expect(errors).toEqual([]);
  } finally {
    await openProject(page, "Cont_1", "demo_study.lctims");     // the other specs use the DDA study
  }
});
