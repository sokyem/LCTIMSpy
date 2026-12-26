import { expect, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

// The demo study: VYPD[isoAsp]GAGVK is 4x up in "Stressed", HLVD[isoAsp]EPQNLIK 2x down,
// the Asp forms unchanged; 3 Control and 3 Stressed runs.
test("experimental design and group comparison", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  await page.getByRole("button", { name: /^Project/ }).click();
  // Let the pick job finish and merge before editing: if it changes the document (earlier specs can
  // leave unpicked targets), an edit sent meanwhile would race it and get a 409 (retried by the app).
  const started = page.waitForResponse((r) => r.url().endsWith("/api/jobs/integrate") && r.request().method() === "POST");
  await page.getByRole("button", { name: "Pick peaks", exact: true }).click();
  const jobId = (await (await started).json()).id as string;
  let appliedRev: number | null = null;
  await expect.poll(async () => {
    const job = await (await page.request.get(`/api/jobs/${jobId}`)).json();
    appliedRev = job.result?.applied_rev ?? null;
    return job.state === "done" && job.result && "merged" in job.result;
  }, { timeout: 45_000 }).toBe(true);
  if (appliedRev != null) await expect(page.getByRole("button", { name: /^Undo Auto-pick peaks/ })).toBeVisible();

  // ---- the volcano: the planted changes come out, in the condition's colour
  await page.locator(".dv-tab").filter({ hasText: "Group comparison" }).click();
  const table = page.getByRole("table", { name: "Group comparison" });
  const row = (target: string) => table.locator("tbody tr").filter({ hasText: target });
  await expect(row("VYPD[isoAsp]GAGVK 2+")).toContainText("▲ up", { timeout: 45_000 });
  await expect(row("VYPD[isoAsp]GAGVK 3+")).toContainText("▲ up");
  await expect(row("VYPDGAGVK 2+").first()).toContainText("–");
  await expect(row("VYPD[isoAsp]GAGVK 2+").locator("td").nth(3)).toHaveText(/^\+(1\.[6-9]|2\.[0-4])/);
  const volcano = page.locator(".plot-volcano");
  await expect(volcano.locator(".legendtext").filter({ hasText: "Stressed vs Control" })).toBeVisible();
  // p instead of q, and a looser fold: the 2x-down isomer counts too
  await page.getByRole("group", { name: "Significance from" }).getByRole("button", { name: "p", exact: true }).click();
  await page.getByLabel("Fold change cutoff").selectOption("0.585");
  await expect(row("HLVD[isoAsp]EPQNLIK 2+")).toContainText("▼ down");
  await shot(page, "groups-1-volcano");

  // A row selects its target everywhere.
  await row("HLVD[isoAsp]EPQNLIK 2+").click();
  await page.locator(".dv-tab").filter({ hasText: "Per condition" }).click();
  const perCond = page.getByRole("tabpanel", { name: "Per condition" });
  await expect(perCond.locator(".pane-title")).toHaveText("HLVDEPQNLIK · 2+");
  const stats = page.getByRole("table", { name: "Condition statistics" });
  await expect(stats.locator("tbody tr")).toHaveCount(4); // 2 isomers x 2 conditions
  await expect(stats.locator("tbody tr").filter({ hasText: "isoAsp" }).filter({ hasText: "Stressed" })).toContainText(/-(0\.[7-9]|1\.[0-2])\d/);
  await expect(page.locator(".plot-boxes .boxlayer .trace")).toHaveCount(4);

  // ---- design: rename a condition, swap the control, leave a run out
  const reps = page.getByRole("tabpanel", { name: "Replicates" });
  await reps.getByRole("button", { name: "Design" }).click();
  const name = reps.getByLabel("Name of Stressed");
  await name.fill("Heat");
  await name.press("Enter");
  await page.locator(".dv-tab").filter({ hasText: "Group comparison" }).click();
  await expect(volcano.locator(".legendtext").filter({ hasText: "Heat vs Control" })).toBeVisible();
  await reps.getByLabel("Heat is the control").click(); // the edit, not the click, checks it
  await expect(reps.getByLabel("Heat is the control")).toBeChecked();
  await expect(row("VYPD[isoAsp]GAGVK 2+")).toContainText("▼ down");
  await expect(volcano.locator(".legendtext").filter({ hasText: "Control vs Heat" })).toBeVisible();
  await page.getByRole("button", { name: "Undo Set control" }).click();
  await expect(row("VYPD[isoAsp]GAGVK 2+")).toContainText("▲ up");

  await reps.getByLabel("Use Stre_1").click();
  await expect(row("VYPD[isoAsp]GAGVK 2+").locator("td").nth(2)).toHaveText("2/3");
  await expect(reps.getByRole("table", { name: "Replicates" }).locator("tr").filter({ hasText: "Stre_1" })).toContainText("excluded");

  // Bulk: put two runs in a new condition.
  await reps.getByRole("button", { name: "Add condition" }).click();
  await expect(reps.getByLabel("Name of Condition 3")).toBeVisible();
  await reps.getByLabel("Select Stre_2").check();
  await reps.getByLabel("Select Stre_3").check();
  await reps.getByRole("toolbar", { name: "Selected replicates" }).getByLabel("Put selected in condition").selectOption({ label: "Condition 3" });
  await expect(reps.getByRole("table", { name: "Replicates" }).locator("tr").filter({ hasText: "Stre_3" }).getByRole("combobox"))
    .toHaveValue(/^c_/);
  // Heat is left with its excluded run only: no test for it, only Condition 3 vs Control.
  await expect(volcano.locator(".legendtext").filter({ hasText: "Condition 3 vs Control" })).toBeVisible();
  await expect(table.locator("tbody tr").filter({ hasText: "Heat" }).first().locator("td").nth(4)).toHaveText("–");

  // Normalisation is a document setting (undoable).
  await page.getByRole("tabpanel", { name: "Group comparison" }).getByLabel("Normalization").selectOption("median");
  await expect.poll(async () => (await (await page.request.get("/api/project")).json()).project.settings.normalization).toBe("median");
  await shot(page, "groups-2-design");

  // ---- export follows the quantity and control on screen
  const exportResponse = page.waitForResponse((r) => r.url().endsWith("/api/results/export"));
  await page.getByRole("tabpanel", { name: "Group comparison" }).getByRole("button", { name: "CSV" }).click();
  const r = await exportResponse;
  expect(r.status()).toBe(200);
  expect(r.request().postDataJSON()).toMatchObject({ table: "groups", metric: "normalized_area" });
  expect(await r.text()).toContain("Condition 3");

  // ---- with fewer than two conditions in use there is nothing to compare
  for (const label of ["Remove condition Condition 3", "Remove condition Heat"]) await reps.getByRole("button", { name: label }).click();
  await expect(page.getByText("Needs two conditions")).toBeVisible();
  for (let i = 0; i < 2; i++) await page.getByRole("button", { name: /^Undo Remove condition/ }).click();
  await expect(volcano).toBeVisible();

  expect(errors).toEqual([]);
});
