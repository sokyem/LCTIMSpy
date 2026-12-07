import { expect, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

test("full isomer workflow in the browser", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));

  // Without the session cookie the API refuses; opening the printed URL
  // authenticates and strips the token from the address bar.
  expect((await page.request.get("/api/datasets")).status()).toBe(401);
  await page.goto("/?token=e2e");
  await expect(page).toHaveURL(/127\.0\.0\.1:\d+\/(\?v=\w+)?$/);

  // ---- 1. datasets
  await expect(page.getByRole("heading", { name: "Datasets" })).toBeVisible();
  await expect(page.getByText("Extracted", { exact: true })).toHaveCount(10); // 3 replicates + PASEF discovery run + 6 study runs
  await expect(page.getByText("Not extracted")).toHaveCount(1);
  for (const name of ["RH5956", "RH5957", "RH5958"]) await page.getByLabel(`Analyse ${name}`).check();
  await expect(page.getByText("3 selected · 3 ready to analyse")).toBeVisible();
  await shot(page, "1-datasets-light");
  await page.getByRole("button", { name: "Next: choose targets" }).click();

  // ---- 2. targets
  await expect(page.getByRole("heading", { name: "Targets", exact: true })).toBeVisible();
  await page.getByPlaceholder("500.25, 700.40").fill("500.25, 700.40");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await expect(page.getByText("2 of 8 plotted")).toBeVisible();
  await page.getByPlaceholder("SPQLEDEAKELQ(-0.98)").fill("SPQLEDEAKELQ");
  await page.getByRole("button", { name: "Calculate" }).click();
  await expect(page.getByRole("cell", { name: "b1 (1+)", exact: true })).toBeVisible();
  await shot(page, "2-targets-light");
  await page.getByRole("button", { name: "Next: open workspace" }).click();

  // ---- 3. workspace: every plot on one screen; two peaks are detected automatically
  await expect(page.getByRole("heading", { name: "Analysis workspace" })).toBeVisible();
  const eic = page.locator(".plot-ws-eic");
  await expect(eic.locator(".scatterlayer .trace")).toHaveCount(6); // 3 samples x 2 targets
  const w1start = page.getByLabel("W1 start (min)");
  const w2start = page.getByLabel("W2 start (min)");
  await expect.poll(async () => Number(await w1start.inputValue())).toBeGreaterThan(0.3);
  expect(Number(await w1start.inputValue())).toBeLessThan(0.4);
  expect(Number(await w2start.inputValue())).toBeGreaterThan(0.7);
  const mob = page.locator('[aria-labelledby="ws-mob-h"] .plot');
  await expect(mob.locator(".scatterlayer .trace").first()).toBeVisible();
  await expect(page.locator(".ws-tile").filter({ hasText: "Significant" })).toContainText("1 / 1");
  await expect(page.locator('[aria-labelledby="ws-map-h"] .heatmaplayer')).toHaveCount(1);
  await shot(page, "3-workspace-light");

  const emit = (loc: typeof eic, name: string, payload: object) =>
    loc.evaluate((el, [n, p]) => (el as unknown as { emit: (n: string, p: object) => void }).emit(n as string, p as object), [name, payload]);

  // Dragging a band edge (what Plotly emits) resizes the shared window: W1 end -> 0.47.
  await emit(eic, "plotly_relayout", { "shapes[0].x1": 0.47 });
  await expect(page.getByLabel("W1 end (min)")).toHaveValue("0.47");

  // Typing a bound updates the bands.
  await page.getByLabel("W2 end (min)").fill("0.88");
  await page.getByLabel("W2 end (min)").press("Enter");
  await expect(page.getByLabel("W2 end (min)")).toHaveValue("0.88");

  // Per-sample alignment: unlinked, moving RH5957's W1 band (shape 2) shifts only its RT offset.
  await page.getByLabel("Move windows together").uncheck();
  const [x0, x1] = await eic.evaluate((el) => {
    const s = (el as unknown as { layout: { shapes: { x0: number; x1: number }[] } }).layout.shapes[2];
    return [s.x0, s.x1];
  });
  await emit(eic, "plotly_relayout", { "shapes[2].x0": x0 + 0.02, "shapes[2].x1": x1 + 0.02 });
  await expect(page.getByLabel("RT offset for RH5957 (min)")).toHaveValue("0.02");
  await expect(page.getByLabel("RT offset for RH5956 (min)")).toHaveValue("0");
  await expect(page.getByLabel("W1 end (min)")).toHaveValue("0.47");

  // A real mouse drag redraws W1 through the box-select gesture.
  await page.getByRole("button", { name: "Redraw W1" }).click();
  const plotArea = eic.locator(".nsewdrag").first();
  const box = (await plotArea.boundingBox())!;
  const xAt = async (rt: number) => {
    const [lo, hi] = await eic.evaluate(
      (el) => (el as unknown as { _fullLayout: { xaxis: { range: number[] } } })._fullLayout.xaxis.range,
    );
    return box.x + ((rt - lo) / (hi - lo)) * box.width;
  };
  await page.mouse.move(await xAt(0.34), box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(await xAt(0.42), box.y + box.height / 2, { steps: 8 });
  await page.mouse.move(await xAt(0.46), box.y + box.height / 2, { steps: 8 });
  await page.mouse.up();
  await expect.poll(async () => Number(await w1start.inputValue())).toBeCloseTo(0.34, 2);
  await expect.poll(async () => Number(await page.getByLabel("W1 end (min)").inputValue())).toBeCloseTo(0.46, 2);
  await expect(page.locator('.rail-window[data-armed="true"]')).toHaveCount(0);

  // Clicking a point in the difference plot leaves that measurement out of the statistics.
  const diffPlot = page.locator(".plot-box");
  const key = await diffPlot.evaluate((el) =>
    (el as unknown as { data: { customdata?: unknown[] }[] }).data.find((d) => d.customdata)!.customdata![0]);
  await emit(diffPlot, "plotly_click", { points: [{ customdata: key, curveNumber: 0, pointNumber: 0 }] });
  const table = page.locator('[aria-labelledby="ws-table-h"]');
  await expect(table.getByText("excluded by you")).toHaveCount(1);
  await expect(page.locator(".ws-tile").filter({ hasText: "Excluded" })).toContainText("1 by you");
  // ...and ticking it in the table puts it back.
  await table.locator('tbody input[type="checkbox"]:not(:checked)').check();
  await expect(table.getByText("excluded by you")).toHaveCount(0);

  // Limiting the 1/K0 range by dragging on the mobilograms changes the measured means.
  const before = await table.locator("tbody tr").first().locator("td").nth(4).innerText();
  await page.getByRole("button", { name: "Limit 1/K0 range" }).click();
  await emit(mob, "plotly_selected", { range: { x: [0.905, 0.9535] }, points: [] });
  await expect(page.getByLabel("Mobility range low (1/K0)")).toHaveValue("0.905");
  await expect.poll(() => table.locator("tbody tr").first().locator("td").nth(4).innerText()).not.toBe(before);
  await page.getByRole("button", { name: "Clear range" }).click();
  await expect(page.getByLabel("Mobility range low (1/K0)")).toHaveCount(0);
  await shot(page, "4-workspace-edited-light");

  // Export: check the response the button fetches. (Waiting on Edge's download
  // event leaves state behind that errors in Playwright's worker teardown.)
  const exportResponse = page.waitForResponse((r) => r.url().endsWith("/api/export"));
  await page.getByRole("button", { name: "Differences CSV" }).click();
  const r = await exportResponse;
  expect(r.status()).toBe(200);
  expect(r.headers()["content-disposition"]).toContain("lctimspy_mobility-difference.csv");

  // ---- spectra and m/z x 1/K0 maps of the RT windows
  const spec = page.locator('[aria-labelledby="ws-spec-h"] .js-plotly-plot');
  const maps = page.locator('[aria-labelledby="ws-4d-h"] .js-plotly-plot');
  await expect(page.locator('[aria-labelledby="ws-spec-h"]')).toContainText("W1 up, W2 mirrored down");
  // Mirror: W1 drawn up, W2 down, and the target m/z is a peak in both.
  await expect.poll(() => spec.evaluate((el) => {
    const d = (el as unknown as { data: { y: (number | null)[] }[] }).data;
    return d.length === 2 && Math.max(...(d[0].y.filter((v) => v != null) as number[])) > 0
      && Math.min(...(d[1].y.filter((v) => v != null) as number[])) < 0;
  })).toBe(true);
  // One heat map per window, on shared axes, with the mean 1/K0 of each window drawn on it.
  await expect.poll(() => maps.evaluate((el) =>
    (el as unknown as { data: { type: string }[] }).data.filter((d) => d.type === "heatmap").length)).toBe(2);
  await expect.poll(() => maps.evaluate((el) =>
    (el as unknown as { data: { marker?: { symbol?: string } }[] }).data.filter((d) => d.marker?.symbol === "diamond-open").length)).toBe(2);
  // Zooming the map in m/z zooms the spectrum too (refetched with finer bins).
  await emit(maps, "plotly_relayout", { "xaxis.range[0]": 499.9, "xaxis.range[1]": 500.6 });
  await expect.poll(() => spec.evaluate((el) =>
    (el as unknown as { layout: { xaxis: { range: number[] } } }).layout.xaxis.range)).toEqual([499.9, 500.6]);
  // Clicking a peak offers its m/z as a new target.
  await emit(spec, "plotly_click", { points: [{ x: 500.4, curveNumber: 0, pointNumber: 0 }] });
  await page.getByRole("button", { name: "Add as target" }).click();
  await expect(page.getByText("Added m/z 500.4000 as a target.")).toBeVisible();
  await expect(page.locator(".ws-tile").filter({ hasText: "Targets" })).toContainText("3");
  await page.getByRole("button", { name: "Reset zoom" }).click();

  // A real click on RH5957's chromatogram (inside its W2 band) focuses it and places
  // the RT cursor; the spectra and maps then show a slice around it.
  await eic.evaluate((el) => el.scrollIntoView({ block: "center" }));
  const rowBox = (await eic.evaluate((el) => {
    const fl = (el as unknown as { _fullLayout: Record<string, { _offset: number; _length: number; d2p: (v: number) => number }> })._fullLayout;
    const r = el.getBoundingClientRect();
    return { x: r.left + fl.xaxis._offset + fl.xaxis.d2p(0.8), y: r.top + fl.yaxis2._offset + fl.yaxis2._length / 2 };
  }));
  await page.mouse.click(rowBox.x, rowBox.y);
  await expect(page.locator('.rail-item[data-focus="true"]')).toContainText("RH5957");
  await expect(page.locator('[aria-labelledby="ws-spec-h"]')).toContainText(/RT 0\.8\d ± 0\.05/);
  await expect.poll(() => maps.evaluate((el) =>
    (el as unknown as { data: { type: string }[] }).data.filter((d) => d.type === "heatmap").length)).toBe(1);
  await page.getByRole("group", { name: "RT slice" }).first().getByRole("button", { name: "RT windows" }).click();

  // Isomer view of the mobilograms: one row per target.
  await page.getByRole("group", { name: "Mobilogram rows" }).getByRole("button", { name: "By isomer" }).click();
  await expect(page.locator('[aria-labelledby="ws-mob-h"]')).toContainText("One row per target");

  // A panel can be maximized and restored.
  await page.getByRole("button", { name: "Maximize Mobilograms" }).click();
  await expect(page.locator(".ws-panel-max")).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(page.locator(".ws-panel-max")).toHaveCount(0);

  // ---- dark theme
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: "Dark" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await shot(page, "5-settings-dark");
  await page.getByRole("button", { name: /Workspace/ }).click();
  await expect(page.locator(".plot-box .scatterlayer .trace").first()).toBeVisible();
  await shot(page, "6-workspace-dark");
  await page.getByRole("button", { name: /Datasets/ }).click();
  await shot(page, "7-datasets-dark");

  expect(errors).toEqual([]);
});
