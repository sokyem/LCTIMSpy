import { expect, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

// The demo's unidentified isomer pair: a DDA-PASEF run, an in-source-CID (CID-TIMS) run of the
// same sample on a shifted gradient, and a PEAKS de novo CSV. No PSMs: the site comes from the
// species' own fragments. Synthetic data shows the views work, not the chemistry.
test("isomerized-residue localisation with de novo import and CID-TIMS confirmation", async ({ page }) => {
  test.setTimeout(300_000);
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  const datasets = (await (await page.request.get("/api/datasets")).json()) as { name: string; path: string }[];
  const dda = datasets.find((d) => d.name.startsWith("Localization_DDA"))!;
  const cid = datasets.find((d) => d.name.startsWith("Localization_CID"))!;
  const denovoPath = dda.path.replace(/Localization_DDA\.d$/, "Localization_DDA.denovo.csv");

  await page.getByRole("button", { name: "Isomer discovery" }).click();
  await page.getByRole("combobox", { name: /^Dataset/ }).selectOption({ label: dda.name });

  // The CID-TIMS run cannot be the DDA run itself.
  const cidSelect = page.getByRole("combobox", { name: /^CID-TIMS run/ });
  await expect(cidSelect.locator("option", { hasText: dda.name })).toHaveCount(0);
  await cidSelect.selectOption({ label: cid.name });
  await page.getByRole("combobox", { name: /^Isomer type/ }).selectOption("auto");

  await page.getByRole("button", { name: "Choose de novo file" }).click();
  await page.getByLabel("Or paste a path").fill(denovoPath);
  await page.getByRole("button", { name: "Choose", exact: true }).click();
  await expect(page.getByText(/peaks: 1 sequences, 1 with a scan/)).toBeVisible();

  await page.getByRole("button", { name: "Run discovery" }).click();
  const table = page.locator("section", { hasText: "Candidates" }).locator("table.data");
  await expect(table.locator("tbody tr").first()).toBeVisible({ timeout: 240_000 });
  await expect(table.locator("th", { hasText: "Site" })).toBeVisible();
  const pair = table.locator("tbody tr", { has: page.locator(".badge", { hasText: "supports" }) }).first();
  await expect(pair).toBeVisible();
  await shot(page, "l1-candidates");

  await pair.click();
  const viewer = page.locator("section", { has: page.getByRole("heading", { name: /^Candidate \d+$/ }) });
  const site = viewer.locator("section", { has: page.getByRole("heading", { name: "Isomerized residue" }) });
  await expect(site.getByText("Most likely in")).toBeVisible();
  await expect(site.getByRole("list", { name: "Ladder segments with site probability" }).locator(".in-bracket").first()).toBeVisible();
  await expect(site.getByText(/de novo GVDAPLKSER/)).toBeVisible();
  // Ratio along the ladder: b and y series.
  await expect(site.locator(".plot-mob .scatterlayer .trace").first()).toBeAttached();
  // The annotated A-vs-B figure replaces the stick mirror.
  await expect(site.getByRole("heading", { name: /^Annotated MS\/MS/ })).toBeVisible();
  await expect(viewer.getByRole("heading", { name: "MS/MS mirror plot" })).toHaveCount(0);
  await expect(site.locator("svg text", { hasText: /^y\d+/ }).first()).toBeAttached();

  // CID-TIMS: site-containing fragments differ in their own mobility; a selected one plots.
  await expect(site.locator(".badge", { hasText: "supports" })).toBeVisible();
  const cidRows = site.locator("table.data", { has: page.locator("th", { hasText: "Contains site" }) }).locator("tbody tr");
  await expect(cidRows.filter({ hasText: "differs" }).first()).toBeVisible();
  await cidRows.filter({ hasText: "same" }).first().click();
  await expect(site.locator(".cid-caption", { hasText: ": same" })).toBeVisible();
  if (SHOTS) {
    await page.setViewportSize({ width: 1440, height: 3200 });
    await page.waitForTimeout(600);
    await site.screenshot({ path: `${SHOTS}/l2-localization.png` });
    await page.setViewportSize({ width: 1440, height: 900 });
  }

  // CSV of the fragment comparison joined with the CID verdicts (built in the page; downloads
  // are not accepted in this config, so only check it is offered).
  await expect(site.getByRole("button", { name: "Fragments CSV" })).toBeEnabled();

  // Leave the demo as it was.
  const runs = (await (await page.request.get("/api/discovery/runs")).json()) as { id: string }[];
  for (const r of runs) await page.request.delete(`/api/discovery/runs/${r.id}`);

  expect(errors).toEqual([]);
});
